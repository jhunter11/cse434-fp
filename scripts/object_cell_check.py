"""Premise check for detector-guided cells: does fine detail outside the detected boxes matter?

A hybrid tokenizer would keep the 8 x 8 grid cells under the detected boxes at full
resolution and pool the other cells (the background) into a few coarse tokens. This
script tests its premise on trained runs, with no training. In each image of the
confirmation set it marks the cells whose centers lie inside any detected box
(``covered_cells``). Then it smooths one set of cells: each smoothed cell gets the
mean of the smoothed cells in its image quadrant, which is what four coarse
background tokens would keep. Two edits run on the trained G and GR runs:

* ``background``: smooth the cells outside every box;
* ``objects``: smooth the cells inside the boxes.

If ``background`` costs little and ``objects`` costs much, detail matters only on
the objects, and a hybrid tokenizer can drop tokens without losing score.

The models never saw smoothed inputs in training, so both edits are a shift of the
input distribution. Compare the two edits with each other, not with zero.
Every result uses the confirmation images, so every result is exploratory.

Example:
    python scripts/object_cell_check.py --work outputs/region-study --cache-dir outputs/region-study/cache
"""

import argparse
import json
import random
import statistics
from pathlib import Path

import torch

from captionbench.custom.experiment import load_feature_cache, load_run, predict_records
from captionbench.custom.probes import covered_cells
from captionbench.custom.region_data import cell_regions, load_region_cache, load_region_run, predict_region_records
from captionbench.data import load_manifest, read_jsonl
from captionbench.evaluation import evaluate

ROOT = Path(__file__).resolve().parents[1]
METRICS = ("cider_d", "meteor", "clipscore", "bleu4_sentence")


def object_mask(boxes, height, width):
    """Cells whose centers lie inside any box ([x1, y1, x2, y2] fractions). Tiny boxes take their center cell."""
    mask = torch.zeros(height, width, dtype=torch.bool)
    for box in boxes:
        top, bottom, left, right = covered_cells(box, height, width)
        mask[top:bottom, left:right] = True
    return mask


def smooth_cells(grid, mask):
    """Give every masked cell the mean of the masked cells in its quadrant. Other cells stay."""
    result = grid.clone()
    _, height, width = grid.shape
    for rows in (slice(0, height // 2), slice(height // 2, height)):
        for columns in (slice(0, width // 2), slice(width // 2, width)):
            part = mask[rows, columns]
            if part.any():
                block = result[:, rows, columns]
                block[:, part] = grid[:, rows, columns][:, part].mean(dim=1, keepdim=True)
    return result


def bootstrap_mean(values, samples, seed):
    generator = random.Random(seed)
    draws = sorted(statistics.fmean(generator.choices(values, k=len(values))) for _ in range(samples))
    return [draws[int(0.025 * samples)], draws[int(0.975 * samples) - 1]]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--work", required=True)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--manifest", default=str(ROOT / "data" / "flickr8k.jsonl"))
    parser.add_argument("--predict-ids", default=str(ROOT / "configs" / "partition" / "confirm-ids.json"))
    parser.add_argument("--arms", nargs="+", default=["G", "GR"], choices=["G", "GR"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 29, 43])
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261130)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    work, cache_dir = Path(args.work), Path(args.cache_dir)
    records = [{**row, "sha256": row["image_sha256"]} for row in load_manifest(args.manifest)]
    by_id = {row["image_id"]: row for row in records}
    predict_ids = json.loads(Path(args.predict_ids).read_text(encoding="utf-8"))
    predict_rows = [by_id[i] for i in predict_ids]
    if any(row["split"] != "val" for row in predict_rows):
        raise ValueError("Check images must come from the validation split")
    cached_rows = [row for row in records if row["split"] in ("train", "val")]
    grids, _ = load_feature_cache(cache_dir / "grid-dinov2.pt", cached_rows)
    regions, _ = load_region_cache(cache_dir / "regions-dinov2-frcnn.pt", cached_rows)
    detections = json.loads((cache_dir / "detections.json").read_text(encoding="utf-8"))

    grids = {i: grids[i] for i in predict_ids}
    regions = {i: regions[i] for i in predict_ids}
    _, height, width = next(iter(grids.values())).shape
    masks = {i: object_mask(detections[i]["boxes"], height, width) for i in predict_ids}
    checked = [i for i in predict_ids if detections[i]["boxes"]]
    edited = {"background": {i: smooth_cells(grids[i], ~masks[i]) if detections[i]["boxes"] else grids[i]
                             for i in predict_ids},
              "objects": {i: smooth_cells(grids[i], masks[i]) if detections[i]["boxes"] else grids[i]
                          for i in predict_ids}}
    covered = [int(masks[i].sum()) for i in checked]

    captions, saved_rows = {}, {}
    for arm in args.arms:
        for seed in args.seeds:
            name = f"region-{arm.lower()}-s{seed}"
            saved = {row["image_id"]: row for row in read_jsonl(work / f"confirm-{name}.jsonl")}
            saved_rows[name] = saved
            if arm == "G":
                model, vocab, _ = load_run(work / "runs" / name, device)

                def caption(source, run_model=model, run_vocab=vocab):
                    return predict_records(run_model, source, predict_rows, run_vocab, device=device, batch_size=64)
            else:
                model, vocab, _ = load_region_run(work / "runs" / name, device)

                def caption(source, run_model=model, run_vocab=vocab):
                    return predict_region_records(run_model, cell_regions(source, regions, include_boxes=False),
                                                  predict_rows, run_vocab, device=device, batch_size=64)
            outputs = {edit: caption(source) for edit, source in (("base", grids), *edited.items())}
            outputs = {edit: {i: " ".join(tokens).strip() for i, tokens in result.items()}
                       for edit, result in outputs.items()}
            differ = [i for i in predict_ids if outputs["base"][i] != saved[i]["caption"]]
            if differ:
                raise AssertionError(f"{name}: {len(differ)} recomputed captions differ from the saved captions")
            unchecked = [i for i in predict_ids if i not in checked
                         and any(outputs[e][i] != outputs["base"][i] for e in edited)]
            if unchecked:
                raise AssertionError(f"{name}: images without boxes changed their caption")
            captions[name] = outputs
            print(f"{name}: captioned", flush=True)
            del model

    manifest_rows = {row["image_id"]: row for row in load_manifest(args.manifest)}
    rows = [{**saved_rows[name][i], "model": f"{name}:{edit}", "caption": outputs[edit][i]}
            for name, outputs in captions.items() for edit in outputs for i in checked]
    result = evaluate([manifest_rows[i] for i in checked], rows, include_meteor=True, split="val",
                      include_clipscore=True, clip_cache={})
    scores = {}
    for row in result["per_image"]:
        scores.setdefault(row["model"], {})[row["image_id"]] = row

    summary = {}
    for arm in args.arms:
        names = [f"region-{arm.lower()}-s{seed}" for seed in args.seeds]
        summary[arm] = {}
        for edit in edited:
            entry = {"changed": statistics.fmean(
                float(captions[n][edit][i] != captions[n]["base"][i]) for n in names for i in checked)}
            for metric in METRICS:
                per_image = [statistics.fmean(scores[f"{n}:{edit}"][i][metric] - scores[f"{n}:base"][i][metric]
                                              for n in names) for i in checked]
                entry[f"delta_{metric}"] = {"mean": statistics.fmean(per_image),
                                            "ci95": bootstrap_mean(per_image, args.bootstrap, args.seed)}
            summary[arm][edit] = entry
        difference = {}
        for metric in METRICS:
            per_image = [statistics.fmean(scores[f"{n}:background"][i][metric] - scores[f"{n}:objects"][i][metric]
                                          for n in names) for i in checked]
            difference[metric] = {"mean": statistics.fmean(per_image),
                                  "ci95": bootstrap_mean(per_image, args.bootstrap, args.seed)}
        summary[arm]["background_minus_objects"] = difference

    output = {"schema": "captionbench-object-cell-check/v1", "status": "exploratory (confirmation images)",
              "images": len(checked), "cells": height * width,
              "cells_inside_boxes": {"mean": statistics.fmean(covered), "median": statistics.median(covered),
                                     "min": min(covered), "max": max(covered)},
              "smoothing": "each smoothed cell gets the mean of the smoothed cells in its image quadrant",
              "decoding": "greedy", "seeds": args.seeds, "arms": summary}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(output, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=1))


if __name__ == "__main__":
    main()
