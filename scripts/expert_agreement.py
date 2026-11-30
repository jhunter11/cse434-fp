"""Flickr8k-Expert agreement: Kendall tau-c of each of the nine scores with human ratings (stage 4, P4).

The protocol is in ``docs/stage4-sealed.md`` ("Flickr8k-Expert protocol"):

* ``ExpertAnnotations.txt`` has 5,822 tab-separated rows: rated image, candidate
  caption ID ``<image>#<k>``, and three expert ratings from 1 to 4. Every rated
  image is a test image.
* The candidate text comes from ``Flickr8k.token.txt``.
* 158 rows rate a caption of the rated image itself. That caption is also a
  reference, so these rows are removed. 5,664 rows stay.
* Score inputs: the rated image, and its five captions from the manifest.
* Each of the three ratings is one judgment (16,992 pairs of score and rating).
  The measure is ``scipy.stats.kendalltau(score, rating, variant="c")`` per score.
* The differences tau(F) - tau(CLIPScore) and tau(F) - tau(BERTScore F1) get a 95%
  bootstrap over rated images (2,000 resamples, seed 20261130). P4 uses the point values.

The script checks the row counts before it scores anything. Per-row scores go to
``outputs/stage4/``, outside git. Aggregates go to ``--output-dir``.

Example:
    python scripts/expert_agreement.py --output-dir outputs/stage4/sealed
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

from scipy.stats import kendalltau

sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = {"rows": 5822, "dropped": 158, "kept": 5664}
DROP_MARGIN = 0.02
DIFFERENCES = {"fusion_minus_clipscore": ("fusion", "clipscore"),
               "fusion_minus_bertscore_f1": ("fusion", "bertscore_f1")}


def parse_expert(path):
    """Rows ``(rated_image, candidate_id, (r1, r2, r3))`` from the tab-separated expert file."""
    rows = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split("\t")
        if len(fields) != 5:
            raise ValueError(f"Line {number}: expected 5 tab-separated fields, got {len(fields)}")
        ratings = tuple(int(f) for f in fields[2:])
        if any(r < 1 or r > 4 for r in ratings):
            raise ValueError(f"Line {number}: a rating is outside 1 to 4")
        rows.append((fields[0], fields[1], ratings))
    return rows


def parse_tokens(path):
    """``{"<image>#<k>": caption}`` from the Flickr8k token file."""
    captions = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            key, text = line.split("\t", 1)
            captions[key] = text.strip()
    return captions


def split_rows(rows):
    """Split into kept rows and rows whose candidate caption belongs to the rated image itself."""
    kept, dropped = [], []
    for row in rows:
        (dropped if row[1].rsplit("#", 1)[0] == row[0] else kept).append(row)
    return kept, dropped


def check_counts(total, dropped, kept, expected=EXPECTED):
    """Print the counts, then stop when one differs from the protocol."""
    print(f"expert rows: {total}, dropped (own image): {dropped}, kept: {kept}", flush=True)
    if (total, dropped, kept) != (expected["rows"], expected["dropped"], expected["kept"]):
        raise SystemExit(f"Row counts differ from the protocol {expected}. Stop and report.")


def flatten(rows, score):
    """Judgments of one score: each row repeats its score once for each of its three ratings."""
    x = [row["scores"][score] for row in rows for _ in row["ratings"]]
    y = [rating for row in rows for rating in row["ratings"]]
    return x, y


def tau_c(rows, score):
    x, y = flatten(rows, score)
    return float(kendalltau(x, y, variant="c").statistic)


def bootstrap_differences(rows, pairs, samples, seed):
    """95% percentile intervals for tau(a) - tau(b), resampling rated images with all their rows."""
    groups = {}
    for row in rows:
        groups.setdefault(row["image_id"], []).append(row)
    names = sorted(groups)
    generator = random.Random(seed)
    draws = {label: [] for label in pairs}
    for _ in range(samples):
        picked = [row for name in generator.choices(names, k=len(names)) for row in groups[name]]
        taus = {s: tau_c(picked, s) for s in {s for pair in pairs.values() for s in pair}}
        for label, (a, b) in pairs.items():
            draws[label].append(taus[a] - taus[b])
    return {label: [sorted(v)[int(0.025 * samples)], sorted(v)[int(0.975 * samples) - 1]]
            for label, v in draws.items()}


def verdicts(taus):
    """P4 and the drop-F-general check, from the point values."""
    p4 = {"tau_fusion": taus["fusion"], "tau_clipscore": taus["clipscore"], "tau_bertscore_f1": taus["bertscore_f1"],
          "above_clipscore": taus["fusion"] > taus["clipscore"],
          "above_bertscore_f1": taus["fusion"] > taus["bertscore_f1"]}
    p4["held"] = p4["above_clipscore"] and p4["above_bertscore_f1"]
    drop = {"rule": f"tau(F) < tau(CLIPScore) - {DROP_MARGIN}", "margin": DROP_MARGIN,
            "triggered": taus["fusion"] < taus["clipscore"] - DROP_MARGIN}
    return p4, drop


def main(argv=None):
    from captionbench.data import load_manifest
    from stage4_scoring import SCORES, load_z_stats, new_cache, provenance, score_set

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--expert", default=str(ROOT / "data" / "flickr8k" / "ExpertAnnotations.txt"))
    parser.add_argument("--tokens", default=str(ROOT / "data" / "flickr8k" / "Flickr8k.token.txt"))
    parser.add_argument("--manifest", default=str(ROOT / "data" / "flickr8k.jsonl"))
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--scores-dir", default=str(ROOT / "outputs" / "stage4"))
    parser.add_argument("--z-stats", help="fusion.json for the fixed z statistics (default: the frozen file)")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261130)
    args = parser.parse_args(argv)

    started = time.perf_counter()
    manifest = {row["image_id"]: row for row in load_manifest(args.manifest)}
    rows = parse_expert(args.expert)
    kept, dropped = split_rows(rows)
    check_counts(len(rows), len(dropped), len(kept))
    tokens = parse_tokens(args.tokens)
    if any(manifest[image]["split"] != "test" for image, _, _ in rows):
        raise SystemExit("A rated image is not a test image. Stop and report.")
    if any(manifest[i]["references"][k] != tokens[f"{i}#{k}"] for i in {r[0] for r in rows} for k in range(5)):
        raise SystemExit("The token file differs from the manifest references. Stop and report.")

    items = [{"image_path": manifest[image]["image_path"], "candidate": tokens[candidate],
              "references": manifest[image]["references"]} for image, candidate, _ in kept]
    cache = new_cache()
    scored = score_set(items, cache, load_z_stats(args.z_stats) if args.z_stats else None)
    print(f"{len(items)} rows scored in {time.perf_counter() - started:.0f}s", flush=True)
    table = [{"image_id": image, "candidate_id": candidate, "ratings": ratings, "scores": s}
             for (image, candidate, ratings), s in zip(kept, scored, strict=True)]
    scores_dir = Path(args.scores_dir)
    scores_dir.mkdir(parents=True, exist_ok=True)
    (scores_dir / "expert-scores.json").write_text(json.dumps(table, indent=1) + "\n", encoding="utf-8")

    taus = {s: tau_c(table, s) for s in SCORES}
    intervals = bootstrap_differences(table, DIFFERENCES, args.bootstrap, args.seed)
    differences = {label: {"value": taus[a] - taus[b], "ci95": intervals[label]}
                   for label, (a, b) in DIFFERENCES.items()}
    p4, drop = verdicts(taus)
    output = {"schema": "captionbench-expert-agreement/v1", "rows": len(rows), "dropped_own_image": len(dropped),
              "kept": len(kept), "rated_images": len({r["image_id"] for r in table}),
              "judgments": 3 * len(kept), "measure": 'scipy.stats.kendalltau(score, rating, variant="c")',
              "tau_c": taus, "differences": differences,
              "interval": f"95% percentile bootstrap over rated images, {args.bootstrap} resamples, seed {args.seed}; "
                          "reported only, P4 uses the point values",
              "p4": p4, "drop_f_general": drop, "provenance": provenance(cache),
              "limit": "protocol from memory of Hessel et al. (2021), not checked against the paper",
              "seconds": round(time.perf_counter() - started, 1)}
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "expert.json").write_text(json.dumps(output, indent=1, default=str) + "\n", encoding="utf-8")
    lines = ["# Flickr8k-Expert agreement", "",
             f"{len(kept)} rows ({len(dropped)} own-image rows removed), {3 * len(kept)} judgments, "
             f"{output['rated_images']} rated images. Kendall tau-c of each score with the expert ratings.", "",
             "| Score | tau-c |", "|---|---|"]
    lines += [f"| {s} | {taus[s]:.4f} |" for s in SCORES]
    lines += ["", "| Difference | Value | 95% CI |", "|---|---|---|"]
    lines += [f"| {label} | {d['value']:+.4f} | [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}] |"
              for label, d in differences.items()]
    lines += ["", f"P4 (tau of F above CLIPScore and above BERTScore F1): {'held' if p4['held'] else 'missed'}.",
              f"Drop F as a general-purpose score (tau(F) below tau(CLIPScore) - {DROP_MARGIN}): "
              f"{'triggered' if drop['triggered'] else 'not triggered'}."]
    (out / "expert.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
