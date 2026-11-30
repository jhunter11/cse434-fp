"""Train one arm of the region study and caption the held-out confirmation images.

Six arms share one frozen DINOv2 encoder, one vocabulary, one optimizer recipe,
the same seeds, the same epoch-selection rule, and the same decoders:

=====  =======================================  ========================================
Arm    Visual tokens                            Visual relation block
=====  =======================================  ========================================
P      8 x 8 DINOv2 grid                        none (the existing plain decoder)
C      8 x 8 DINOv2 grid                        content attention, geometry off
G      8 x 8 DINOv2 grid                        content attention + grid geometry bias
BC     detected boxes + whole view              content attention, geometry off
BG     detected boxes + whole view              content attention + ORT box geometry
BGK    detected boxes + whole view              BG + per-box classification loss
=====  =======================================  ========================================

P, C and G use the existing ``Captioner`` (variants ``plain`` and
``relation_only``). This is the P/C/G comparison of the Part 1 review. BC, BG
and BGK use ``RegionCaptioner``. Every arm gets the same learning rate; the
older CLI default gave relation runs a different one.

The script fits on train6000, selects the epoch on search800, and captions the
confirmation images with greedy and three-beam decoding from the same weights.
It refuses test images.

Example:
    python scripts/train_region_decoder.py --arm BG --seed 17 --cache-dir outputs/region-study/cache \
        --work outputs/region-study
"""

import argparse
import hashlib
import json
import time
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import torch

from captionbench.custom.experiment import (build_vocab, fit_condition, load_feature_cache, predict_records)
from captionbench.custom.models import ModelConfig
from captionbench.custom.region_data import (box_classification_report, cell_regions, fit_region_condition,
                                             object_cell_regions,
                                             load_region_cache, predict_region_records)
from captionbench.custom.regions import RegionOptions
from captionbench.data import load_manifest, write_jsonl

ROOT = Path(__file__).resolve().parents[1]
ARMS = {
    "P": {"kind": "grid", "variant": "plain", "geometry": False},
    "C": {"kind": "grid", "variant": "relation_only", "geometry": False},
    "G": {"kind": "grid", "variant": "relation_only", "geometry": True},
    "BC": {"kind": "box", "options": {"relation": True, "geometry": False, "classify": False}},
    "BG": {"kind": "box", "options": {"relation": True, "geometry": True, "classify": False}},
    "BGK": {"kind": "box", "options": {"relation": True, "geometry": True, "classify": True}},
    # Control arms, added after the first results (see docs/region-study.md, "Control arms").
    "GR": {"kind": "cells", "boxes": False, "options": {"relation": True, "geometry": True, "classify": False}},
    "GB": {"kind": "cells", "boxes": True, "options": {"relation": True, "geometry": True, "classify": False}},
    # Tile-count controls, added after the GR and GB results (docs/region-study.md, "Tile-count controls").
    "GR4": {"kind": "cells", "boxes": False, "cells_per_side": 2,
            "options": {"relation": True, "geometry": True, "classify": False}},
    "GR16": {"kind": "cells", "boxes": False, "cells_per_side": 4,
             "options": {"relation": True, "geometry": True, "classify": False}},
    # Hybrid arm, added after the background check (docs/region-study.md, "Hybrid arm OC").
    "OC": {"kind": "object_cells", "options": {"relation": True, "geometry": True, "classify": False}},
}
DESCRIPTIONS = {
    "P": "plain decoder on the frozen DINOv2 8x8 grid",
    "C": "grid + content relation block (geometry off)",
    "G": "grid + relation block with grid geometry bias",
    "BC": "detected boxes + content relation block (geometry off)",
    "BG": "detected boxes + relation block with ORT box geometry",
    "BGK": "detected boxes + ORT box geometry + per-box classification",
    "GR": "whole view + 64 grid cells as regions, ORT geometry over cell boxes (control)",
    "GB": "whole view + detected boxes + 64 grid cells as regions, ORT geometry (control)",
    "GR4": "whole view + 4 tiles (2x2 means of the grid) as regions, ORT geometry (control)",
    "GR16": "whole view + 16 tiles (4x4 means of the grid) as regions, ORT geometry (control)",
    "OC": "whole view + grid cells under the detected boxes and their joining box + 4 background means (hybrid)",
}


def arm_inputs(arm_key, cache_dir, cached_rows):
    """Load the visual inputs of one arm: grid features for P, C and G, packed regions for the rest.

    ``cached_rows`` must be exactly the records that the caches were built from.
    Returns ``(inputs, cache_meta)``.
    """
    arm, cache_dir = ARMS[arm_key], Path(cache_dir)
    if arm["kind"] == "grid":
        return load_feature_cache(cache_dir / "grid-dinov2.pt", cached_rows)
    regions, cache_meta = load_region_cache(cache_dir / "regions-dinov2-frcnn.pt", cached_rows)
    if arm["kind"] in ("cells", "object_cells"):
        grids, grid_meta = load_feature_cache(cache_dir / "grid-dinov2.pt", cached_rows)
        if arm["kind"] == "cells":
            regions = cell_regions(grids, regions, include_boxes=arm["boxes"],
                                   cells_per_side=arm.get("cells_per_side"))
        else:
            regions = object_cell_regions(grids, regions)
        cache_meta = {**cache_meta, "cache_file_sha256": [cache_meta["cache_file_sha256"],
                                                          grid_meta["cache_file_sha256"]]}
    return regions, cache_meta


def write_captions(caption, rows, path_for, name, arm_key, seed, beams, model_id, digest, device):
    """Caption ``rows`` with greedy decoding and with ``beams`` beams, and write one JSONL file per decode.

    ``caption(num_beams)`` returns {image_id: tokens}. ``path_for(model_name)`` gives each output path.
    Returns {model_name: {"path", "sha256"}}.
    """
    image_ids = [row["image_id"] for row in rows]
    outputs = {}
    for num_beams, model_name in ((1, name), (beams, f"region-{arm_key.lower()}-beam-s{seed}")):
        started = time.perf_counter()
        captions = {image_id: " ".join(tokens).strip() for image_id, tokens in caption(num_beams).items()}
        latency = (time.perf_counter() - started) / len(rows)
        empty = sorted(image_id for image_id, text in captions.items() if not text)
        if empty or set(captions) != set(image_ids):
            raise RuntimeError(f"Caption coverage failed: {len(empty)} empty, {len(captions)} of {len(image_ids)}")
        generation = ({"strategy": "greedy", "max_new_tokens": 24} if num_beams == 1 else
                      {"strategy": "beam", "num_beams": num_beams, "length_penalty": 1.0, "max_new_tokens": 24})
        path = path_for(model_name)
        write_jsonl(path, [{
            "image_id": row["image_id"], "model": model_name, "caption": captions[row["image_id"]],
            "model_id": model_id, "revision": digest[:40], "latency_seconds": latency, "device": device,
            "device_name": torch.cuda.get_device_name(0) if device == "cuda" else "CPU",
            "latency_scope": "decoder only, batched; the frozen encoder and detector are excluded",
            "generation": generation, "precision": "float32", "torch_version": version("torch"),
            "image_sha256": row["image_sha256"], "baseline_type": "decoder trained from scratch",
        } for row in rows])
        outputs[model_name] = {"path": str(path.resolve()),
                               "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    return outputs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--arm", choices=list(ARMS), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--manifest", default=str(ROOT / "data" / "flickr8k.jsonl"))
    parser.add_argument("--search-ids", default=str(ROOT / "configs" / "partition" / "search-ids.json"))
    parser.add_argument("--predict-ids", default=str(ROOT / "configs" / "partition" / "confirm-ids.json"))
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--work", required=True, help="Study folder. Runs go to <work>/runs, captions to <work>")
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=9e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--box-loss-weight", type=float, default=0.5)
    parser.add_argument("--beams", type=int, default=3)
    parser.add_argument("--limit-train-images", type=int, help="Smoke runs only")
    args = parser.parse_args(argv)

    arm = ARMS[args.arm]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    work = Path(args.work)
    name = f"region-{args.arm.lower()}-s{args.seed}"
    run_dir = work / "runs" / name
    records = [{**row, "sha256": row["image_sha256"]} for row in load_manifest(args.manifest)]
    by_id = {row["image_id"]: row for row in records}
    search_ids = json.loads(Path(args.search_ids).read_text(encoding="utf-8"))
    predict_ids = json.loads(Path(args.predict_ids).read_text(encoding="utf-8"))
    train_rows = [row for row in records if row["split"] == "train"]
    if args.limit_train_images:
        train_rows = train_rows[:args.limit_train_images]
    search_rows = [by_id[image_id] for image_id in search_ids]
    predict_rows = [by_id[image_id] for image_id in predict_ids]
    if any(row["split"] != "val" for row in [*search_rows, *predict_rows]):
        raise ValueError("Search and prediction images must come from the validation split")
    if set(search_ids) & set(predict_ids):
        raise ValueError("Search and prediction images must not overlap")

    cache_dir = Path(args.cache_dir)
    cached_rows = [row for row in records if row["split"] in ("train", "val")]
    vocab = build_vocab(train_rows, min_freq=2)
    common = dict(seed=args.seed, epochs=args.epochs, batch_size=args.batch_size, learning_rate=args.learning_rate,
                  weight_decay=args.weight_decay, max_length=30, device=device)
    if arm["kind"] == "grid":
        features, cache_meta = arm_inputs(args.arm, cache_dir, cached_rows)
        channels = features[train_rows[0]["image_id"]].shape[0]
        config = ModelConfig(feature_channels=channels, d_model=args.width, n_heads=args.heads, n_layers=args.layers,
                             ff_dim=2 * args.width, dropout=args.dropout, max_length=32,
                             embedding_init_std=args.width ** -0.5, use_relation_geometry=arm["geometry"])
        model, result = fit_condition(features, train_rows, search_rows, vocab, run_dir, variant=arm["variant"],
                                      model_config=config, **common)
        allocated = sum(p.numel() for p in model.parameters())
        inactive = (sum(p.numel() for p in model.visual_relation.geometry_bias.parameters())
                    if args.arm == "C" else 0)
        active = allocated - inactive

        def caption(num_beams):
            return predict_records(model, features, predict_rows, vocab, device=device, batch_size=64,
                                   num_beams=num_beams)
        box_report = None
    else:
        regions, cache_meta = arm_inputs(args.arm, cache_dir, cached_rows)
        channels = regions[train_rows[0]["image_id"]]["packed"].shape[1] - 5
        class_names = cache_meta["source"]["class_names"]
        config = ModelConfig(feature_channels=channels, d_model=args.width, n_heads=args.heads, n_layers=args.layers,
                             ff_dim=2 * args.width, dropout=args.dropout, max_length=32,
                             embedding_init_std=args.width ** -0.5)
        options = RegionOptions(num_classes=len(class_names), **arm["options"])
        model, result = fit_region_condition(regions, train_rows, search_rows, vocab, run_dir, config, options,
                                             box_loss_weight=args.box_loss_weight, **common)
        allocated = result["metadata"]["allocated_parameters"]
        active = result["metadata"]["trainable_parameters"]

        def caption(num_beams):
            return predict_region_records(model, regions, predict_rows, vocab, device=device, batch_size=64,
                                          num_beams=num_beams)
        box_report = (box_classification_report(model, regions, predict_rows, class_names, device=device)
                      if options.classify else None)

    for epoch in result["epochs"]:
        print(json.dumps({key: round(value, 4) if isinstance(value, float) else value
                          for key, value in epoch.items()}), flush=True)
    digest = hashlib.sha256((run_dir / "best.pt").read_bytes()).hexdigest()
    model_id = (f"CaptionBench region study arm {args.arm}: {DESCRIPTIONS[args.arm]}; decoder from scratch "
                f"(width {args.width}, {args.layers} layers, {active} active parameters)")
    outputs = write_captions(caption, predict_rows, lambda model_name: work / f"confirm-{model_name}.jsonl", name,
                             args.arm, args.seed, args.beams, model_id, digest, device)
    summary = {"arm": args.arm, "description": DESCRIPTIONS[args.arm], "seed": args.seed, "model": name,
               "allocated_parameters": allocated, "active_parameters": active,
               "vocabulary_size": len(vocab), "best_epoch": result["best_epoch"], "epochs_requested": args.epochs,
               "best_search_token_loss": result["best_validation_loss"], "checkpoint_sha256": digest,
               "settings": {"width": args.width, "layers": args.layers, "heads": args.heads, "dropout": args.dropout,
                            "batch_size": args.batch_size, "learning_rate": args.learning_rate,
                            "weight_decay": args.weight_decay,
                            "box_loss_weight": args.box_loss_weight if args.arm == "BGK" else 0.0},
               "cache_file_sha256": cache_meta["cache_file_sha256"], "outputs": outputs,
               "model_config": asdict(config)}
    if box_report is not None:
        rows = box_report.pop("rows")
        summary["box_classification_confirm"] = box_report
        (run_dir / "box-predictions.json").write_text(json.dumps(rows) + "\n", encoding="utf-8")
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({key: summary[key] for key in ("model", "best_epoch", "best_search_token_loss",
                                                     "active_parameters")}))


if __name__ == "__main__":
    main()
