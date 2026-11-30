"""Metric panel: which caption metrics register grounding?

Seven metrics in four families:

* n-gram and synonym match against references: sentence BLEU-4, METEOR, CIDEr-D;
* image-text embedding: CLIPScore (no references);
* text embeddings against references: BERTScore F1, sentence-embedding cosine;
* NLI cross-encoder against references (reads both texts together).

Two pairwise tests, both free of each metric's scale and zero point:

1. Own-image preference. Each caption is scored on its own image (pixels and
   references) and on five donor images (the fixed cyclic shifts of
   ``grounding_gap.py``). The value is the share of donor comparisons in which the
   own image scores higher. Ties count one half. 0.5 means the metric cannot tell
   the own image from another one.
2. Object-swap preference. N1 (``region_probes.py``, variant ``swap1``) gave each
   trained decoder the evidence of another object, and the decoder wrote a new
   caption. On the own image, the value is the share of changed captions in which
   the original caption scores higher than the swapped one. Ties count one half.

The blind share (donor mean / own mean) is also reported, but it depends on the
zero point of each metric, so it does not compare across metric families.

Every result uses the confirmation images, so every result is exploratory.

Example:
    python scripts/metric_panel.py --work outputs/region-study \
        --baselines outputs/study-improve/val-blip-base.jsonl outputs/study-improve/val-blip-large.jsonl
"""

import argparse
import json
import random
import statistics
import time
from pathlib import Path

from captionbench.data import load_manifest, read_jsonl
from captionbench.evaluation import evaluate

ROOT = Path(__file__).resolve().parents[1]
SHIFTS = (1, 37, 73, 109, 151)
METRICS = ("bleu4_sentence", "meteor", "cider_d", "clipscore", "bertscore_f1", "sbert_cosine", "nli_entailment")
FAMILIES = {"bleu4_sentence": "n-gram", "meteor": "n-gram and synonyms", "cider_d": "n-gram (tf-idf)",
            "clipscore": "image-text embedding", "bertscore_f1": "token embeddings vs references",
            "sbert_cosine": "sentence embedding vs references", "nli_entailment": "NLI cross-encoder vs references"}
GROUPS = {"grid arms": ("P", "C", "G"), "box arms": ("BC", "BG", "BGK")}


def win(first, second):
    return 1.0 if first > second else 0.5 if first == second else 0.0


def bootstrap(values, samples, seed):
    generator = random.Random(seed)
    draws = sorted(statistics.fmean(generator.choices(values, k=len(values))) for _ in range(samples))
    return [draws[int(0.025 * samples)], draws[int(0.975 * samples) - 1]]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--work", required=True)
    parser.add_argument("--split", default="val", help="manifest split of the images (default val)")
    parser.add_argument("--captions-dir", help="folder of the caption files (default: --work)")
    parser.add_argument("--captions-prefix", default="confirm-",
                        help="caption file name is <prefix><run>.jsonl, for example test-region-g-s17.jsonl")
    parser.add_argument("--probes-dir", help="folder of the <run>-swap1.jsonl files (default: <work>/probes)")
    parser.add_argument("--output-dir", help="folder for the result files (default: <work>/results)")
    parser.add_argument("--stem", default="metric-panel", help="result file stem (default metric-panel)")
    parser.add_argument("--status", default="exploratory (confirmation images)")
    parser.add_argument("--title", default="Metric panel (exploratory, confirmation images)")
    parser.add_argument("--manifest", default=str(ROOT / "data" / "flickr8k.jsonl"))
    parser.add_argument("--image-ids", default=str(ROOT / "configs" / "partition" / "confirm-ids.json"))
    parser.add_argument("--baselines", nargs="*", default=[])
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 29, 43])
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261130)
    args = parser.parse_args(argv)

    started = time.perf_counter()
    work = Path(args.work)
    captions_dir = Path(args.captions_dir) if args.captions_dir else work
    probes_dir = Path(args.probes_dir) if args.probes_dir else work / "probes"
    results = Path(args.output_dir) if args.output_dir else work / "results"
    image_ids = sorted(json.loads(Path(args.image_ids).read_text(encoding="utf-8")))
    keep = set(image_ids)
    by_id = {row["image_id"]: row for row in load_manifest(args.manifest) if row["split"] == args.split}
    records = [by_id[i] for i in image_ids]
    runs = {f"region-{arm.lower()}-s{seed}": arm for arms in GROUPS.values() for arm in arms for seed in args.seeds}
    base_rows = [row for name in runs for row in read_jsonl(captions_dir / f"{args.captions_prefix}{name}.jsonl")]
    baseline_rows = [row for path in args.baselines for row in read_jsonl(path) if row["image_id"] in keep]
    swap_rows = [row for name in runs for row in read_jsonl(probes_dir / f"{name}-swap1.jsonl")]
    plan_ids = {name: {row["image_id"] for row in read_jsonl(probes_dir / f"{name}-swap1.jsonl")} for name in runs}
    baselines = sorted({row["model"] for row in baseline_rows})

    clip_cache, semantic_cache = {}, {}
    own = evaluate(records, [*base_rows, *baseline_rows, *swap_rows], include_meteor=True, split=args.split,
                   include_clipscore=True, clip_cache=clip_cache, include_semantic=True,
                   semantic_cache=semantic_cache)
    own_scores = {}
    for row in own["per_image"]:
        own_scores.setdefault(row["model"], {})[row["image_id"]] = row
    print(f"own-image scoring done in {time.perf_counter() - started:.0f}s", flush=True)
    donor_scores = []
    stripped = [{k: v for k, v in row.items() if k != "image_sha256"} for row in [*base_rows, *baseline_rows]]
    for shift in SHIFTS:
        donors = image_ids[shift:] + image_ids[:shift]
        swapped = [{"image_id": i, "split": args.split, "image_path": by_id[d]["image_path"],
                    "references": by_id[d]["references"]} for i, d in zip(image_ids, donors, strict=True)]
        result = evaluate(swapped, stripped, include_meteor=True, split=args.split, include_clipscore=True,
                          clip_cache=clip_cache, include_semantic=True, semantic_cache=semantic_cache)
        table = {}
        for row in result["per_image"]:
            table.setdefault(row["model"], {})[row["image_id"]] = row
        donor_scores.append(table)
        print(f"shift {shift} done in {time.perf_counter() - started:.0f}s", flush=True)

    systems = [*runs, *baselines]
    per_system = {}
    for name in systems:
        entry = {}
        for metric in METRICS:
            own_values = {i: own_scores[name][i][metric] for i in image_ids}
            donor_values = {i: [table[name][i][metric] for table in donor_scores] for i in image_ids}
            image_win = {i: statistics.fmean(win(own_values[i], d) for d in donor_values[i]) for i in image_ids}
            own_mean = statistics.fmean(own_values.values())
            donor_mean = statistics.fmean(statistics.fmean(v) for v in donor_values.values())
            entry[metric] = {"own": own_mean, "donor": donor_mean,
                             "blind_share": donor_mean / own_mean if own_mean else None,
                             "image_win": image_win}
            if name in runs:
                swap_name = f"{name}:swap1"
                changed = [i for i in sorted(plan_ids[name])
                           if own_scores[swap_name][i]["caption"] != own_scores[name][i]["caption"]]
                entry[metric]["swap_win"] = {i: win(own_values[i], own_scores[swap_name][i][metric]) for i in changed}
        per_system[name] = entry

    def group_summary(names, key):
        """Per image, average over the systems of a group, then the image mean and a bootstrap interval."""
        result = {}
        for metric in METRICS:
            per_image = {}
            for name in names:
                for i, value in per_system[name][metric][key].items():
                    per_image.setdefault(i, []).append(value)
            values = [statistics.fmean(v) for v in per_image.values()]
            result[metric] = {"value": statistics.fmean(values), "images": len(values),
                              "ci95": bootstrap(values, args.bootstrap, args.seed)}
        return result

    groups = {label: [name for name, arm in runs.items() if arm in arms] for label, arms in GROUPS.items()}
    groups["all decoders"] = list(runs)
    summary = {"own_image_preference": {label: group_summary(names, "image_win") for label, names in groups.items()},
               "object_swap_preference": {label: group_summary(names, "swap_win") for label, names in groups.items()}}
    if baselines:
        summary["own_image_preference"]["BLIP (released)"] = group_summary(baselines, "image_win")
    blind = {metric: {label: statistics.fmean(per_system[n][metric]["blind_share"] for n in names)
                      for label, names in {**groups, **({"BLIP (released)": baselines} if baselines else {})}.items()}
             for metric in METRICS}
    output = {"schema": "captionbench-metric-panel/v1", "status": args.status,
              "images": len(image_ids), "seeds": args.seeds, "shifts": list(SHIFTS), "decoding": "greedy",
              "families": FAMILIES, "summary": summary, "blind_share": blind,
              "per_system": {name: {m: {k: v for k, v in e.items() if k not in ("image_win", "swap_win")}
                                    | ({"swap_changed": len(e["swap_win"])} if "swap_win" in e else {})
                                    for m, e in entry.items()} for name, entry in per_system.items()},
              "scorer_provenance": {"clipscore": own["provenance"]["clipscore"],
                                    "semantic": own["provenance"]["semantic"]},
              "seconds": round(time.perf_counter() - started, 1)}
    results.mkdir(parents=True, exist_ok=True)
    (results / f"{args.stem}.json").write_text(json.dumps(output, indent=1, default=str) + "\n", encoding="utf-8")
    lines = [f"# {args.title}", "",
             "Own-image preference: share of donor comparisons in which the caption scores higher on its own image "
             "(0.5 = no preference). Object-swap preference: share of N1-changed captions in which the original "
             "caption scores higher on the own image. Ties count one half. 95% image bootstrap intervals.", "",
             "| Metric | Family | Own image: decoders | Own image: BLIP | Object swap: decoders | Blind share: decoders |",
             "|---|---|---|---|---|---|"]

    def cell(entry):
        return f"{entry['value']:.3f} [{entry['ci95'][0]:.3f}, {entry['ci95'][1]:.3f}]"
    for metric in METRICS:
        blip = summary["own_image_preference"].get("BLIP (released)", {}).get(metric)
        lines.append(f"| {metric} | {FAMILIES[metric]} | {cell(summary['own_image_preference']['all decoders'][metric])} | "
                     f"{cell(blip) if blip else 'n/a'} | {cell(summary['object_swap_preference']['all decoders'][metric])} | "
                     f"{blind[metric]['all decoders']:.3f} |")
    lines += ["", "| Metric | Own image: grid arms | Own image: box arms | Object swap: grid arms | Object swap: box arms |",
              "|---|---|---|---|---|"]
    for metric in METRICS:
        lines.append(f"| {metric} | {cell(summary['own_image_preference']['grid arms'][metric])} | "
                     f"{cell(summary['own_image_preference']['box arms'][metric])} | "
                     f"{cell(summary['object_swap_preference']['grid arms'][metric])} | "
                     f"{cell(summary['object_swap_preference']['box arms'][metric])} |")
    (results / f"{args.stem}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
