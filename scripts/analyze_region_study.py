"""Summarize the region study: per-seed scores, seed spread, and paired arm contrasts.

Inputs (written by run_region_study.py):
  <work>/results/grounding-gap.json   scores on own and other images, one entry per caption file
  <work>/per-image.json               matched per-image scores
  <work>/runs/region-*/summary.json   training summaries

The contrasts are fixed in advance (``CONTRASTS``). They were written before any
region-study score existed. All of them use the 200 confirmation images, which
earlier work has already inspected, so every result here is exploratory.

Uncertainty: for each image, average a metric over the three seeds of each arm,
then take the arm difference. Resample images with replacement (the same images
for both arms) and report the 2.5 and 97.5 percentiles of the mean difference.
The interval conditions on these three trained seeds. It does not cover training
randomness beyond them. Per-seed differences are reported next to it.
Corpus BLEU-4 is a corpus statistic, so it gets point estimates only.

The sealed test run (docs/sealed-test.md) uses the same script with other input
and output paths and a different status label. The defaults give the study files.
"""

import argparse
import json
import random
import statistics
from pathlib import Path

ARMS = ("P", "C", "G", "BC", "BG", "BGK", "GR", "GB", "GR4", "GR16", "OC")
CONTRASTS = [
    ("C", "P", "content relation block over grid cells (Part 1: C minus P)"),
    ("G", "C", "grid geometry bias (Part 1 primary: G minus C)"),
    ("BC", "C", "detected boxes instead of grid cells, both content-only"),
    ("BG", "BC", "ORT box geometry (box-study primary: BG minus BC)"),
    ("BGK", "BG", "per-box classification loss"),
    ("BG", "G", "box geometry model versus grid geometry model"),
    # Control arms, added after the first results (docs/region-study.md, "Control arms").
    ("GR", "G", "control: grid cells through the region model and ORT geometry"),
    ("GB", "GR", "control: detected boxes added to the grid cells"),
    ("GB", "BG", "control: grid cells added to the detected boxes"),
    # Tile-count controls, added after the GR and GB results (docs/region-study.md, "Tile-count controls").
    ("GR4", "BG", "tile control: 4 uniform tiles versus the detected boxes (median 4 boxes per image)"),
    ("GR4", "GR", "tile control: 4 tiles versus 64 cells"),
    ("GR16", "GR", "tile control: 16 tiles versus 64 cells"),
    # Hybrid arm, added after the background check (docs/region-study.md, "Hybrid arm OC").
    ("OC", "GR", "hybrid: object cells and 4 background means versus all 64 cells"),
    ("OC", "GR16", "hybrid versus 16 uniform tiles"),
    ("OC", "BG", "hybrid versus the detected box features"),
]
PER_IMAGE_METRICS = ("meteor", "cider_d", "clipscore", "bleu4_sentence")
TABLE_METRICS = ("bleu4_corpus", "meteor", "cider_d", "clipscore")
DECODES = {"greedy": "", "beam3": "-beam"}


def model_name(arm, decode, seed):
    return f"region-{arm.lower()}{DECODES[decode]}-s{seed}"


def spread(values):
    return {"mean": statistics.fmean(values), "sd": statistics.stdev(values) if len(values) > 1 else 0.0,
            "min": min(values), "max": max(values), "per_seed": values}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--work", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 29, 43])
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261130)
    parser.add_argument("--gap", help="Default: <work>/results/grounding-gap.json")
    parser.add_argument("--per-image", help="Default: <work>/per-image.json")
    parser.add_argument("--runs", help="Default: <work>/runs")
    parser.add_argument("--output-json", help="Default: <work>/results/region-study.json")
    parser.add_argument("--output-md", help="Default: <work>/results/region-study.md")
    parser.add_argument("--status", default="exploratory (confirmation200, already inspected)")
    parser.add_argument("--multiplicity", default="no multiplicity correction (exploratory)")
    parser.add_argument("--title", default="# Region study results (exploratory, confirmation200)")
    args = parser.parse_args(argv)

    work = Path(args.work)
    gap = json.loads(Path(args.gap or work / "results" / "grounding-gap.json").read_text(encoding="utf-8"))
    per_image = json.loads(Path(args.per_image or work / "per-image.json").read_text(encoding="utf-8"))
    models = gap["models"]
    image_ids = sorted({row["image_id"] for row in per_image})
    scores = {}
    for row in per_image:
        scores.setdefault(row["model"], {})[row["image_id"]] = row

    arms_present = [arm for arm in ARMS
                    if all(model_name(arm, d, s) in models for d in DECODES for s in args.seeds)]
    missing = [arm for arm in ARMS if arm not in arms_present]
    table = {}
    for decode in DECODES:
        for arm in arms_present:
            names = [model_name(arm, decode, seed) for seed in args.seeds]
            entry = {metric: spread([models[name]["metrics"][metric]["matched"] for name in names])
                     for metric in TABLE_METRICS}
            for metric in ("cider_d", "clipscore"):
                entry[f"{metric}_grounding_gap"] = spread([models[name]["metrics"][metric]["gap"] for name in names])
            entry["caption_words"] = spread([models[name]["caption_tokens_mean"] for name in names])
            table[f"{arm}/{decode}"] = entry
    baselines = {name: {metric: models[name]["metrics"][metric]["matched"] for metric in TABLE_METRICS}
                 for name in models if not name.startswith("region-")}

    rng = random.Random(args.bootstrap_seed)
    draws = [[rng.randrange(len(image_ids)) for _ in image_ids] for _ in range(args.bootstrap)]
    contrasts = []
    for a, b, meaning in CONTRASTS:
        if a not in arms_present or b not in arms_present:
            continue
        for decode in DECODES:
            for metric in PER_IMAGE_METRICS:
                a_names = [model_name(a, decode, s) for s in args.seeds]
                b_names = [model_name(b, decode, s) for s in args.seeds]
                diffs = [statistics.fmean(scores[n][i][metric] for n in a_names)
                         - statistics.fmean(scores[n][i][metric] for n in b_names) for i in image_ids]
                means = sorted(statistics.fmean(diffs[k] for k in draw) for draw in draws)
                low, high = means[int(0.025 * args.bootstrap)], means[int(0.975 * args.bootstrap) - 1]
                per_seed = [statistics.fmean(scores[an][i][metric] for i in image_ids)
                            - statistics.fmean(scores[bn][i][metric] for i in image_ids)
                            for an, bn in zip(a_names, b_names)]
                contrasts.append({"contrast": f"{a} - {b}", "meaning": meaning, "decode": decode, "metric": metric,
                                  "difference": statistics.fmean(diffs), "ci95": [low, high],
                                  "interval_excludes_zero": low > 0 or high < 0,
                                  "per_seed_difference": per_seed,
                                  "seeds_same_sign": all(v > 0 for v in per_seed) or all(v < 0 for v in per_seed)})

    training = {}
    for path in sorted(Path(args.runs or work / "runs").glob("region-*/summary.json")):
        summary = json.loads(path.read_text(encoding="utf-8"))
        training[summary["model"]] = {key: summary.get(key) for key in (
            "arm", "seed", "best_epoch", "best_search_token_loss", "allocated_parameters", "active_parameters",
            "checkpoint_sha256", "box_classification_confirm")}
    box = [training[name]["box_classification_confirm"] for name in training
           if training[name].get("box_classification_confirm")]
    box_summary = None
    if box:
        box_summary = {"accuracy": spread([item["accuracy"] for item in box]),
                       "majority_class": box[0]["majority_class"],
                       "majority_baseline_accuracy": box[0]["majority_baseline_accuracy"],
                       "boxes": box[0]["boxes"], "label_source": box[0]["label_source"]}

    result = {"schema": "captionbench-region-study/v1", "status": args.status,
              "images": len(image_ids), "seeds": args.seeds, "arms_present": arms_present, "arms_missing": missing,
              "scorer": gap["scorer_provenance"], "prediction_files": gap["prediction_files"],
              "interval": "95% percentile bootstrap over shared images, seed-averaged per image; conditional on the "
                          f"three trained seeds; {args.multiplicity}",
              "table": table, "baselines_same_scorer": baselines, "contrasts": contrasts,
              "box_classification": box_summary, "training": training}
    Path(args.output_json or work / "results" / "region-study.json").write_text(
        json.dumps(result, indent=1) + "\n", encoding="utf-8")

    lines = [args.title, "",
             f"Seeds: {args.seeds}. Arms present: {', '.join(arms_present)}."
             + (f" Missing: {', '.join(missing)}." if missing else ""), "",
             "| Arm | Decode | BLEU-4 | METEOR | CIDEr-D | CLIPScore | CLIPScore gap | Active params | Best epochs |",
             "|---|---|---:|---:|---:|---:|---:|---:|---|"]
    for key, entry in table.items():
        arm, decode = key.split("/")
        runs = [training.get(model_name(arm, "greedy", s), {}) for s in args.seeds]
        lines.append(f"| {arm} | {decode} | " + " | ".join(
            f"{entry[m]['mean']:.4f} ± {entry[m]['sd']:.4f}" for m in TABLE_METRICS)
            + f" | {entry['clipscore_grounding_gap']['mean']:.4f} | {runs[0].get('active_parameters')} | "
            + ", ".join(str(r.get("best_epoch")) for r in runs) + " |")
    for name, values in sorted(baselines.items()):
        lines.append(f"| {name} | released | " + " | ".join(f"{values[m]:.4f}" for m in TABLE_METRICS)
                     + " | | | |")
    lines += ["", "Values are means ± sample SD over seeds. BLEU-4 is corpus BLEU-4.", "",
              "| Contrast | Decode | Metric | Difference | 95% CI | Per-seed differences |", "|---|---|---|---:|---|---|"]
    for item in contrasts:
        lines.append(f"| {item['contrast']} | {item['decode']} | {item['metric']} | {item['difference']:+.4f} | "
                     f"[{item['ci95'][0]:+.4f}, {item['ci95'][1]:+.4f}] | "
                     + ", ".join(f"{v:+.4f}" for v in item["per_seed_difference"]) + " |")
    if box_summary:
        lines += ["", f"Per-box classification (BGK) on confirmation boxes: accuracy "
                      f"{box_summary['accuracy']['mean']:.3f} (seeds {', '.join(f'{v:.3f}' for v in box_summary['accuracy']['per_seed'])}); "
                      f"majority class '{box_summary['majority_class']}' gives {box_summary['majority_baseline_accuracy']:.3f}. "
                      f"{box_summary['boxes']} boxes. Labels are detector pseudo-labels."]
    Path(args.output_md or work / "results" / "region-study.md").write_text("\n".join(lines) + "\n",
                                                                             encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
