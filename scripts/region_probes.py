"""N1 and N2: inference probes of the trained region-study runs. No weight changes.

N1, object swap (``captionbench.custom.probes``). For each confirmation image
with a detected object, the script gives target regions the top-box content of a
donor image whose top box has another class. A donor class must be nameable with
the decoder vocabulary. Two variants run:

* ``swap1`` (primary, as ``docs/audit-plan.md`` declares): the top-scoring box only;
* ``swap`` (secondary): every box of the top box's class.

We wrote ``swap`` first and ran it on seed 17. We then added ``swap1`` because
the audit plan declares one box. Both variants are reported. Each arm captions
the edited input with greedy decoding. The script counts:

* ``changed``: the caption differs from the unedited caption;
* ``dropped``: of the captions that named the target class, the share that no
  longer name it;
* ``adopted``: of the captions that did not name the donor class, the share that
  now name it.

Prediction, written before any run: box arms (BC, BG, BGK) change the object word
more often than grid arms (P, C, G). Null: no difference.

N2, geometry permutation. Images with at least two object boxes are eligible.
Scope "relation" permutes the positions that the relation geometry term sees.
Scope "all" permutes every position input. P, C, and BC have no geometry term,
so under scope "relation" they must not change. The script stops if they do.
Prediction: BG and BGK lose more score than G. Null: no difference.

Control arms (GR, GB, GR4, GR16; see ``docs/region-study.md``). Their tokens
come from the grid and the region cache through ``cell_regions``, so each control
arm sees the same feature edit through its own tokens:

* N1: the grid arms' edited grid (and, for GB, the box arms' edited box) goes
  through ``cell_regions``. GB has two more variants: ``swap1-box`` edits only its
  box token and ``swap1-cells`` edits only its grid cells.
* N2: scope "relation" gives the geometry term the positions of other regions,
  for every region except the whole view (cells, and boxes for GB). Scope "all"
  moves the same positions in the input.

Every edited input set covers all 200 confirmation images, in the same batches
as the original captions. Images outside a probe keep their original input, so
their captions must not change. This checks that decoding is repeatable.

Outputs: ``<work>/results/probes.json`` and ``probes.md`` (aggregate numbers
only) and the edited captions in ``<work>/probes/`` (local files).
Every result uses the confirmation images, so every result is exploratory.

Example:
    python scripts/region_probes.py --work outputs/region-study --cache-dir outputs/region-study/cache
"""

import argparse
import json
import random
import statistics
import time
from pathlib import Path

import torch

from captionbench.coco_words import PHRASES, WORD_TO_CLASS, class_mentions
from captionbench.custom.experiment import load_feature_cache, load_run, predict_records
from captionbench.custom.probes import (RelationBoxOverride, derangement, object_indices, permute_object_boxes,
                                        permuted_grid_geometry, shuffle_grid_cells, swap_grid_cells,
                                        swap_region_features, with_relation_boxes)
from captionbench.custom.region_data import (IGNORE_LABEL, cell_regions, load_region_cache, load_region_run,
                                             object_cell_regions, predict_region_records)
from captionbench.data import load_manifest, read_jsonl, write_jsonl
from captionbench.evaluation import evaluate

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("P", "C", "G", "BC", "BG", "BGK", "GR", "GB", "GR4", "GR16", "OC")
STUDY_ARMS = ("P", "C", "G", "BC", "BG", "BGK")
CACHE_SPLITS = {"val": ("train", "val"), "test": ("test",)}
GRID_ARMS, BOX_ARMS = ("P", "C", "G"), ("BC", "BG", "BGK")
# Control arms: (include the detected boxes, tiles per side or None for the 8 x 8 cells).
# OC (the hybrid arm) uses object_cell_regions instead: (None, None).
CELL_ARMS = {"GR": (False, None), "GB": (True, None), "GR4": (False, 2), "GR16": (False, 4), "OC": (None, None)}
METRICS = ("cider_d", "clipscore", "meteor", "bleu4_sentence")
N1_CONTRASTS = [("BC", "C"), ("BG", "G"), ("BGK", "BG"),
                ("GR", "G"), ("GB", "BG"), ("GB", "GR"), ("GR4", "GR"), ("GR16", "GR"), ("OC", "GR"), ("OC", "BG")]
N2_CONTRASTS = [("BG", "G"), ("BGK", "G"), ("BG", "BC"), ("GR", "G"), ("GB", "BG"), ("GB", "GR"), ("OC", "GR")]
N1_VARIANTS = {"swap1": "only the top-scoring box (declared in docs/audit-plan.md; primary)",
               "swap": "every box of the top box's class (secondary)",
               "swap1-box": "GB only: the top box edit on the box token, grid cells unchanged",
               "swap1-cells": "GB only: the top box edit on the grid cells, box token unchanged"}


def nameable(class_name, words):
    """True when the vocabulary holds a word or a whole phrase that names the class."""
    return (any(word in words for word, name in WORD_TO_CLASS.items() if name == class_name)
            or any(all(token in words for token in phrase.split())
                   for phrase, name in PHRASES.items() if name == class_name))


def swap_plan(image_ids, regions, class_names, words, seed):
    top = {}
    for image_id in image_ids:
        label = int(regions[image_id]["labels"][1])
        if label != IGNORE_LABEL:
            top[image_id] = class_names[label]
    generator = random.Random(seed)
    plan = {}
    for image_id in sorted(top):
        donors = [other for other in sorted(top)
                  if other != image_id and top[other] != top[image_id] and nameable(top[other], words)]
        if not donors:
            continue
        donor = generator.choice(donors)
        labels = regions[image_id]["labels"]
        targets = [index for index in range(1, len(labels))
                   if int(labels[index]) != IGNORE_LABEL and class_names[int(labels[index])] == top[image_id]]
        plan[image_id] = {"target_class": top[image_id], "target_regions": targets, "donor": donor,
                          "donor_class": top[donor]}
    return plan


def bootstrap_mean(values, samples, seed):
    generator = random.Random(seed)
    draws = sorted(statistics.fmean(generator.choices(values, k=len(values))) for _ in range(samples))
    return [draws[int(0.025 * samples)], draws[int(0.975 * samples) - 1]]


def spread(values):
    return {"mean": statistics.fmean(values), "sd": statistics.stdev(values) if len(values) > 1 else 0.0,
            "per_seed": values}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--work", required=True)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--manifest", default=str(ROOT / "data" / "flickr8k.jsonl"))
    parser.add_argument("--predict-ids", default=str(ROOT / "configs" / "partition" / "confirm-ids.json"))
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=None,
                        help="default: every arm (the six study arms with --swap1-only). "
                             "GR, GB, GR4 and GR16 are the control arms")
    parser.add_argument("--split", choices=list(CACHE_SPLITS), default="val",
                        help="split of the predicted images; the cache holds train and val, or test")
    parser.add_argument("--runs-dir", help="folder of the run checkpoints (default: <work>/runs)")
    parser.add_argument("--captions-dir", help="folder of the unedited caption files (default: --work)")
    parser.add_argument("--captions-prefix", default="confirm-", help="caption file name is <prefix><run>.jsonl")
    parser.add_argument("--probes-dir", help="folder for the edited caption files (default: <work>/probes)")
    parser.add_argument("--results-dir", help="folder for the result files (default: <work>/results)")
    parser.add_argument("--swap1-only", action="store_true",
                        help="run N1 swap1 alone: no swap, no GB variants, no N2, no scoring; "
                             "writes <run>-swap1.jsonl and swap1-only.json")
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 29, 43])
    parser.add_argument("--probe-seed", type=int, default=20261130)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--no-meteor", action="store_true")
    args = parser.parse_args(argv)
    args.arms = args.arms or list(STUDY_ARMS if args.swap1_only else ARMS)
    only = args.swap1_only
    if only and not set(args.arms) <= set(STUDY_ARMS):
        parser.error("--swap1-only runs the six study arms only")

    started = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    work, cache_dir = Path(args.work), Path(args.cache_dir)
    runs_dir = Path(args.runs_dir) if args.runs_dir else work / "runs"
    captions_dir = Path(args.captions_dir) if args.captions_dir else work
    probe_dir = Path(args.probes_dir) if args.probes_dir else work / "probes"
    results_dir = Path(args.results_dir) if args.results_dir else work / "results"
    records = [{**row, "sha256": row["image_sha256"]} for row in load_manifest(args.manifest)]
    by_id = {row["image_id"]: row for row in records}
    predict_ids = json.loads(Path(args.predict_ids).read_text(encoding="utf-8"))
    predict_rows = [by_id[image_id] for image_id in predict_ids]
    if any(row["split"] != args.split for row in predict_rows):
        raise ValueError(f"Probe images must come from the {args.split} split")
    cached_rows = [row for row in records if row["split"] in CACHE_SPLITS[args.split]]
    grids, _ = load_feature_cache(cache_dir / "grid-dinov2.pt", cached_rows)
    regions, region_meta = load_region_cache(cache_dir / "regions-dinov2-frcnn.pt", cached_rows)
    class_names = region_meta["source"]["class_names"]
    channels = regions[predict_ids[0]]["packed"].shape[1] - 5

    runs = [(arm, seed) for seed in args.seeds for arm in args.arms]
    vocabularies = set()
    for arm, seed in runs:
        checkpoint = torch.load(runs_dir / f"region-{arm.lower()}-s{seed}" / "best.pt", map_location="cpu",
                                weights_only=True)
        vocabularies.add(json.dumps(checkpoint["metadata"]["vocabulary"], sort_keys=True))
    if len(vocabularies) != 1:
        raise ValueError("The runs do not share one vocabulary")
    words = set(json.loads(vocabularies.pop())["words"])

    # Fixed edits, shared by every arm and seed, so every comparison is paired.
    plan = swap_plan(predict_ids, regions, class_names, words, args.probe_seed)
    n1_ids = sorted(plan)
    eligible = [] if only else sorted(image_id for image_id in predict_ids
                                      if len(object_indices(regions[image_id]["packed"], channels)) >= 2)
    n2_set = set(eligible)
    cell_count = next(iter(grids.values()))[0].numel()
    fixed_order = derangement(cell_count, torch.Generator().manual_seed(args.probe_seed))
    box_moved, grid_shuffled = {}, {}
    for index, image_id in enumerate(predict_ids if not only else []):
        generator = torch.Generator().manual_seed(args.probe_seed + index)
        moved, changed = permute_object_boxes(regions[image_id]["packed"], channels, generator)
        box_moved[image_id] = moved if image_id in n2_set else regions[image_id]["packed"]
        if image_id in n2_set and not changed:
            raise AssertionError("An eligible image did not change")
        grid_shuffled[image_id] = (shuffle_grid_cells(grids[image_id], derangement(cell_count, generator))
                                   if image_id in n2_set else grids[image_id])
    # Two N1 variants. "swap1": only the top-scoring box, as the audit plan declares (primary).
    # "swap": every box of the top box's class (secondary).
    grid_swapped = {"swap": {}, "swap1": {}}
    region_swapped = {"swap": {}, "swap1": {}}
    cells_replaced = {"swap": [], "swap1": []}
    for image_id in predict_ids:
        for variant in grid_swapped:
            grid_swapped[variant][image_id], region_swapped[variant][image_id] = grids[image_id], regions[image_id]
        if image_id not in plan:
            continue
        item = plan[image_id]
        packed, donor_packed = regions[image_id]["packed"], regions[item["donor"]]["packed"]
        for variant, targets in (("swap", item["target_regions"]), ("swap1", [1])):
            boxes = [packed[index, channels:channels + 4].tolist() for index in targets]
            grid_swapped[variant][image_id], count = swap_grid_cells(
                grids[image_id], boxes, grids[item["donor"]], donor_packed[1, channels:channels + 4].tolist())
            cells_replaced[variant].append(count)
            region_swapped[variant][image_id] = {"packed": swap_region_features(
                packed, channels, torch.tensor(targets), donor_packed[1, :channels])}
    print(f"N1: {len(n1_ids)} images. N2: {len(eligible)} images with two or more boxes.", flush=True)

    probe_dir.mkdir(parents=True, exist_ok=True)
    captions, base_rows = {}, {}
    for arm, seed in runs:
        name = f"region-{arm.lower()}-s{seed}"
        saved = {row["image_id"]: row for row in read_jsonl(captions_dir / f"{args.captions_prefix}{name}.jsonl")}
        base_rows[name] = saved
        if arm in GRID_ARMS:
            model, vocab, _ = load_run(runs_dir / name, device)

            def caption(features, run_model=model):
                return predict_records(run_model, features, predict_rows, vocab, device=device, batch_size=64)
            outputs = {"base": caption(grids), "swap1": caption(grid_swapped["swap1"])} if only else {
                "base": caption(grids), "swap": caption(grid_swapped["swap"]),
                "swap1": caption(grid_swapped["swap1"]), "all": caption(grid_shuffled)}
            if arm != "P" and not only:
                with permuted_grid_geometry(model, fixed_order):
                    outputs["relation"] = caption(grids)
        elif arm in CELL_ARMS:
            model, vocab, _ = load_region_run(runs_dir / name, device)
            include_boxes, side = CELL_ARMS[arm]

            def caption(inputs, run_model=model):
                return predict_region_records(run_model, inputs, predict_rows, vocab, device=device, batch_size=64)

            def build(grid_source, region_source, boxes=include_boxes, tiles=side, hybrid=arm == "OC"):
                grid_part = {i: grid_source[i] for i in predict_ids}
                region_part = {i: region_source[i] for i in predict_ids}
                if hybrid:
                    # The detected boxes choose the cells; the region cache boxes are not edited by N1.
                    return object_cell_regions(grid_part, region_part)
                return cell_regions(grid_part, region_part, include_boxes=boxes, cells_per_side=tiles)
            base_inputs = build(grids, regions)
            moved = {}
            for index, image_id in enumerate(predict_ids):
                packed = base_inputs[image_id]["packed"]
                if image_id in n2_set:
                    moved[image_id], changed = permute_object_boxes(
                        packed, channels, torch.Generator().manual_seed(args.probe_seed + index))
                    if not changed:
                        raise AssertionError("An eligible image did not change")
                else:
                    moved[image_id] = packed
            relation_inputs = {i: {"packed": with_relation_boxes(base_inputs[i]["packed"],
                                                                 moved[i][:, channels:channels + 4])}
                               for i in predict_ids}
            outputs = {"base": caption(base_inputs),
                       "swap": caption(build(grid_swapped["swap"], region_swapped["swap"])),
                       "swap1": caption(build(grid_swapped["swap1"], region_swapped["swap1"])),
                       "all": caption({i: {"packed": moved[i]} for i in predict_ids}),
                       "relation": predict_region_records(RelationBoxOverride(model), relation_inputs, predict_rows,
                                                          vocab, device=device, batch_size=64)}
            if include_boxes:
                outputs["swap1-box"] = caption(build(grids, region_swapped["swap1"]))
                outputs["swap1-cells"] = caption(build(grid_swapped["swap1"], regions))
        else:
            model, vocab, _ = load_region_run(runs_dir / name, device)

            def caption(inputs, run_model=model):
                return predict_region_records(run_model, inputs, predict_rows, vocab, device=device, batch_size=64)
            if only:
                outputs = {"base": caption(regions), "swap1": caption(region_swapped["swap1"])}
            else:
                relation_inputs = {image_id: {"packed": with_relation_boxes(
                    regions[image_id]["packed"], box_moved[image_id][:, channels:channels + 4])}
                    for image_id in predict_ids}
                outputs = {"base": caption(regions), "swap": caption(region_swapped["swap"]),
                           "swap1": caption(region_swapped["swap1"]),
                           "all": caption({image_id: {"packed": box_moved[image_id]} for image_id in predict_ids}),
                           "relation": predict_region_records(RelationBoxOverride(model), relation_inputs,
                                                              predict_rows, vocab, device=device, batch_size=64)}
        outputs = {probe: {image_id: " ".join(tokens).strip() for image_id, tokens in result.items()}
                   for probe, result in outputs.items()}
        mismatched = [image_id for image_id in predict_ids if outputs["base"][image_id] != saved[image_id]["caption"]]
        if mismatched:
            raise AssertionError(f"{name}: {len(mismatched)} recomputed captions differ from the saved captions")
        for probe, scope_ids in (("swap", set(n1_ids)), ("swap1", set(n1_ids)), ("swap1-box", set(n1_ids)),
                                 ("swap1-cells", set(n1_ids)), ("all", n2_set), ("relation", n2_set)):
            if probe not in outputs:
                continue
            outside = [i for i in predict_ids if i not in scope_ids and outputs[probe][i] != outputs["base"][i]]
            if outside and not (probe == "relation" and arm in GRID_ARMS):  # G's grid bias edit acts on every image
                raise AssertionError(f"{name}/{probe}: {len(outside)} unedited images changed their caption")
        if arm in ("C", "BC") and "relation" in outputs and outputs["relation"] != outputs["base"]:
            raise AssertionError(f"{name}: an arm without a geometry term changed under the relation permutation")
        for probe, result in outputs.items():
            if probe != "base":
                write_jsonl(probe_dir / f"{name}-{probe}.jsonl",
                            [{**saved[i], "model": f"{name}:{probe}", "caption": result[i]} for i in predict_ids])
        captions[name] = outputs
        print(f"{name}: captioned in {time.perf_counter() - started:.0f}s", flush=True)
        del model
        if device == "cuda":
            torch.cuda.empty_cache()

    if only:
        changed = {name: sum(outputs["swap1"][i] != outputs["base"][i] for i in n1_ids)
                   for name, outputs in captions.items()}
        summary = {"schema": "captionbench-region-probes-swap1-only/v1", "split": args.split,
                   "probe_seed": args.probe_seed, "predicted_images": len(predict_ids), "n1_images": len(n1_ids),
                   "changed_captions": changed, "seconds": round(time.perf_counter() - started, 1)}
        results_dir.mkdir(parents=True, exist_ok=True)
        (results_dir / "swap1-only.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
        print(json.dumps(summary, indent=1))
        return

    # Score every caption set on the probe images, in two evaluate calls with one CLIP cache.
    clip_cache, scores = {}, {}
    manifest_rows = {row["image_id"]: row for row in load_manifest(args.manifest)}
    for scope, ids, probes in (("n1", n1_ids, ("base", "swap", "swap1", "swap1-box", "swap1-cells")),
                               ("n2", eligible, ("base", "all", "relation"))):
        rows = [{**base_rows[name][i], "model": f"{name}:{probe}", "caption": outputs[probe][i]}
                for name, outputs in captions.items() for probe in probes if probe in outputs for i in ids]
        result = evaluate([manifest_rows[i] for i in ids], rows, include_meteor=not args.no_meteor, split=args.split,
                          include_clipscore=True, clip_cache=clip_cache)
        for row in result["per_image"]:
            scores.setdefault(scope, {}).setdefault(row["model"], {})[row["image_id"]] = row
    metrics = [m for m in METRICS if not (args.no_meteor and m == "meteor")]

    n1_runs, n2_runs = {variant: {} for variant in N1_VARIANTS}, {}
    for name, outputs in captions.items():
        base = outputs["base"]
        named = [i for i in n1_ids if plan[i]["target_class"] in class_mentions(base[i])]
        unnamed = [i for i in n1_ids if plan[i]["donor_class"] not in class_mentions(base[i])]
        for variant, per_run in n1_runs.items():
            if variant not in outputs:
                continue
            swap = outputs[variant]
            per_run[name] = {
                "changed": {i: float(swap[i] != base[i]) for i in n1_ids},
                "dropped": {i: float(plan[i]["target_class"] not in class_mentions(swap[i])) for i in named},
                "adopted": {i: float(plan[i]["donor_class"] in class_mentions(swap[i])) for i in unnamed},
                **{f"delta_{m}": {i: scores["n1"][f"{name}:{variant}"][i][m] - scores["n1"][f"{name}:base"][i][m]
                                  for i in n1_ids} for m in metrics}}
        n2_runs[name] = {}
        for scope in ("relation", "all"):
            if scope not in outputs:
                continue
            n2_runs[name][scope] = {
                "changed": {i: float(outputs[scope][i] != base[i]) for i in eligible},
                **{f"delta_{m}": {i: scores["n2"][f"{name}:{scope}"][i][m] - scores["n2"][f"{name}:base"][i][m]
                                  for i in eligible} for m in metrics}}

    def summarize(per_run, arms):
        """Per arm: mean over images per seed, the seed spread, and an image bootstrap of the seed average."""
        table = {}
        for arm in arms:
            names = [f"region-{arm.lower()}-s{seed}" for seed in args.seeds]
            if not all(name in per_run and per_run[name] for name in names):
                continue
            table[arm] = {}
            for key in per_run[names[0]]:
                shared = sorted(set.intersection(*(set(per_run[name][key]) for name in names)))
                if not shared:
                    continue
                averaged = [statistics.fmean(per_run[name][key][i] for name in names) for i in shared]
                table[arm][key] = {**spread([statistics.fmean(per_run[name][key].values()) for name in names]),
                                   "images": len(shared), "seed_average": statistics.fmean(averaged),
                                   "ci95": bootstrap_mean(averaged, args.bootstrap, args.probe_seed)}
        return table

    def contrasts(per_run, pairs):
        result = {}
        for first, second in pairs:
            a_names = [f"region-{first.lower()}-s{seed}" for seed in args.seeds]
            b_names = [f"region-{second.lower()}-s{seed}" for seed in args.seeds]
            if not all(name in per_run and per_run[name] for name in a_names + b_names):
                continue
            entry = {}
            for key in per_run[a_names[0]]:
                if key not in per_run[b_names[0]]:
                    continue
                shared = sorted(set.intersection(*(set(per_run[name][key]) for name in a_names + b_names)))
                if not shared:
                    continue
                differences = [statistics.fmean(per_run[a][key][i] for a in a_names)
                               - statistics.fmean(per_run[b][key][i] for b in b_names) for i in shared]
                entry[key] = {"difference": statistics.fmean(differences), "images": len(shared),
                              "ci95": bootstrap_mean(differences, args.bootstrap, args.probe_seed)}
            result[f"{first} - {second}"] = entry
        return result

    def pool(per_run, arms, label):
        """Average the per-image values of several arms, seed by seed, under the name region-<label>-s<seed>."""
        pooled = {}
        for seed in args.seeds:
            runs_of_seed = [per_run[f"region-{arm.lower()}-s{seed}"] for arm in arms]
            pooled[f"region-{label}-s{seed}"] = {
                key: {i: statistics.fmean(run[key][i] for run in runs_of_seed)
                      for i in set.intersection(*(set(run[key]) for run in runs_of_seed))}
                for key in ("changed", "dropped", "adopted")}
        return pooled

    def counts(values):
        tally = {}
        for value in values:
            tally[value] = tally.get(value, 0) + 1
        return dict(sorted(tally.items(), key=lambda item: -item[1]))

    n2_by_scope = {scope: {name: runs[scope] for name, runs in n2_runs.items() if scope in runs}
                   for scope in ("relation", "all")}
    result = {
        "schema": "captionbench-region-probes/v1", "status": "exploratory (confirmation images)",
        "seeds": args.seeds, "probe_seed": args.probe_seed, "decoding": "greedy, max 24 new tokens",
        "n1": {"images": len(n1_ids), "grid_cells": cell_count,
               "target_classes": counts(plan[i]["target_class"] for i in n1_ids),
               "donor_classes": counts(plan[i]["donor_class"] for i in n1_ids),
               "mean_target_regions": {"swap1": 1.0,
                                       "swap": statistics.fmean(len(plan[i]["target_regions"]) for i in n1_ids)},
               "variants": {variant: {
                   "meaning": N1_VARIANTS[variant],
                   "mean_grid_cells_replaced": statistics.fmean(cells_replaced[variant.split("-")[0]]),
                   "arms": summarize(per_run, ARMS), "contrasts": contrasts(per_run, N1_CONTRASTS),
                   "pooled": (contrasts({**pool(per_run, BOX_ARMS, "box"), **pool(per_run, GRID_ARMS, "grid")},
                                        [("BOX", "GRID")])
                              if set(STUDY_ARMS) <= set(args.arms) and variant in ("swap", "swap1") else None)}
                   for variant, per_run in n1_runs.items() if per_run}},
        "n2": {"images": len(eligible), "grid_cells": cell_count,
               "scopes": {scope: {"arms": summarize(per_run, ARMS), "contrasts": contrasts(per_run, N2_CONTRASTS)}
                          for scope, per_run in n2_by_scope.items()},
               "controls": "P has no relation block. C and BC have no geometry term: their relation-scope captions "
                           "equal the original captions (checked).",
               "control_arms": "GR, GB, GR4, GR16: scope relation moves every region position except the whole "
                               "view (cells, and boxes for GB) inside the geometry term only"},
        "seconds": round(time.perf_counter() - started, 1),
    }
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "probes.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    (results_dir / "probes.md").write_text(markdown(result, metrics), encoding="utf-8")
    print((results_dir / "probes.md").read_text(encoding="utf-8"))


def markdown(result, metrics):
    def cell(entry, scale=1.0, digits=3):
        if not entry:
            return "n/a"
        return f"{entry['seed_average'] * scale:.{digits}f} [{entry['ci95'][0] * scale:.{digits}f}, {entry['ci95'][1] * scale:.{digits}f}]"

    def diff(entry, digits=3):
        if not entry:
            return "n/a"
        return f"{entry['difference']:+.{digits}f} [{entry['ci95'][0]:+.{digits}f}, {entry['ci95'][1]:+.{digits}f}]"

    n1, n2 = result["n1"], result["n2"]
    lines = ["# Region-study probes (exploratory)", "",
             f"Greedy decoding. Seeds {result['seeds']}. Each value is the image mean of the seed average, "
             "with a 95% image bootstrap interval. The interval conditions on these seeds.", "",
             "## N1: object swap", "",
             f"{n1['images']} images. Target classes: {n1['target_classes']}.", "",
             f"Donor classes: {n1['donor_classes']}.", "",
             f"Mean target regions per image (all-class variant): {n1['mean_target_regions']['swap']:.2f}.", ""]
    for variant, block in n1["variants"].items():
        lines += [f"### Variant {variant}: {block['meaning']}", "",
                  f"Mean grid cells replaced: {block['mean_grid_cells_replaced']:.1f} of {n1['grid_cells']}.", "",
                  "| Arm | Caption changed | Target word dropped | Donor word adopted | CIDEr-D change |",
                  "|---|---|---|---|---|"]
        for arm, entry in block["arms"].items():
            lines.append(f"| {arm} | {cell(entry.get('changed'))} | {cell(entry.get('dropped'))} | "
                         f"{cell(entry.get('adopted'))} | {cell(entry.get('delta_cider_d'))} |")
        lines += ["", "| Contrast | Changed | Dropped | Adopted |", "|---|---|---|---|"]
        for name, entry in {**block["contrasts"], **(block["pooled"] or {})}.items():
            lines.append(f"| {name} | {diff(entry.get('changed'))} | {diff(entry.get('dropped'))} | "
                         f"{diff(entry.get('adopted'))} |")
        lines.append("")
    lines += ["## N2: geometry permutation", "", f"{n2['images']} images with two or more object boxes. "
              + n2["controls"], ""]
    for scope, block in n2["scopes"].items():
        lines += [f"### Scope: {scope}", "", "| Arm | Caption changed | " + " | ".join(f"{m} change" for m in metrics)
                  + " |", "|---|---|" + "---|" * len(metrics)]
        for arm, entry in block["arms"].items():
            lines.append(f"| {arm} | {cell(entry.get('changed'))} | "
                         + " | ".join(cell(entry.get(f"delta_{m}")) for m in metrics) + " |")
        lines += ["", "| Contrast | Changed | " + " | ".join(f"{m} change" for m in metrics) + " |",
                  "|---|---|" + "---|" * len(metrics)]
        for name, entry in block["contrasts"].items():
            lines.append(f"| {name} | {diff(entry.get('changed'))} | "
                         + " | ".join(diff(entry.get(f"delta_{m}")) for m in metrics) + " |")
        lines.append("")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
