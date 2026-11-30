"""Paraphrase control (stage 4, prediction P5): does a score prefer a passive paraphrase to a role swap?

The role-swap test of ``role_swap_check.py`` assumes that a score which reads meaning
prefers the original sentence to its role swap. A score could also fail that test
because it matches word order. This control separates the two readings. For each
training reference that both rules convert (``passive_paraphrase.train_pairs``), it
scores three texts on the same image:

* the passive paraphrase (same meaning, other word order);
* the role swap (same words, other meaning);
* the original.

CLIPScore uses the image. The reference metrics use the other four references of
the image. The value of each of the nine scores is the share of pairs in which it
prefers the passive to the role swap (ties count one half), with a 95% cluster
bootstrap over images. Secondary: original against role swap, original against passive.

P5 holds when F is below 0.70 and BERTScore F1 is below 0.60. Each part is reported.

The script reads training references only. It refuses any other split. It writes
aggregates to ``results/metric-panel/sealed/paraphrase.json`` and ``.md``, and the
scores of each pair (no text) to ``outputs/stage4/paraphrase-scores.json``.

Example:
    python scripts/paraphrase_check.py --manifest data/flickr8k.jsonl
"""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from passive_paraphrase import train_pairs  # noqa: E402
from role_swap_check import cluster_bootstrap  # noqa: E402
from stage4_scoring import SCORES, new_cache, provenance, score_set, win  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_PAIRS, EXPECTED_IMAGES = 109, 80
COMPARISONS = {"passive_over_swap": ("passive", "swap"), "original_over_swap": ("original", "swap"),
               "original_over_passive": ("original", "passive")}
P5_LIMITS = {"fusion": 0.70, "bertscore_f1": 0.60}


def shares(scores, images, comparison, samples, seed):
    """Share, interval, and ties for one score in one comparison. ``scores`` maps a kind to a list of values."""
    first, second = COMPARISONS[comparison]
    wins = [win(a, b) for a, b in zip(scores[first], scores[second], strict=True)]
    return {"value": statistics.fmean(wins), "ci95": cluster_bootstrap(wins, images, samples, seed),
            "ties": sum(w == 0.5 for w in wins)}


def p5_verdict(summary):
    """P5: F below 0.70 and BERTScore F1 below 0.60 on the passive-over-swap share. Both must hold."""
    parts = {m: {"value": summary[m]["passive_over_swap"]["value"], "limit": limit,
                 "holds": summary[m]["passive_over_swap"]["value"] < limit} for m, limit in P5_LIMITS.items()}
    return {"parts": parts, "held": all(p["holds"] for p in parts.values())}


def main(argv=None):
    from captionbench.data import load_manifest

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--manifest", default=str(ROOT / "data" / "flickr8k.jsonl"))
    parser.add_argument("--split", default="train")
    parser.add_argument("--output-dir", default=str(ROOT / "results" / "metric-panel" / "sealed"))
    parser.add_argument("--scores-dir", default=str(ROOT / "outputs" / "stage4"))
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261130)
    args = parser.parse_args(argv)
    if args.split != "train":
        raise SystemExit("The paraphrase control uses training references only.")

    started = time.perf_counter()
    rows = [row for row in load_manifest(args.manifest) if row["split"] == args.split]
    pairs = train_pairs(rows)
    images = [pair["image_id"] for pair in pairs]
    print(f"{len(rows)} images, {len(pairs)} pairs from {len(set(images))} images", flush=True)
    if (len(pairs), len(set(images))) != (EXPECTED_PAIRS, EXPECTED_IMAGES):
        raise SystemExit(f"Expected {EXPECTED_PAIRS} pairs from {EXPECTED_IMAGES} images (docs/stage4-sealed.md)")

    cache = new_cache()
    per_kind = {}
    for kind in ("passive", "swap", "original"):
        per_kind[kind] = score_set([{"image_path": p["image_path"], "candidate": p[kind], "references": p["others"]}
                                    for p in pairs], cache)
        print(f"{kind} scored in {time.perf_counter() - started:.0f}s", flush=True)
    by_score = {s: {kind: [row[s] for row in per_kind[kind]] for kind in per_kind} for s in SCORES}

    summary = {s: {c: shares(by_score[s], images, c, args.bootstrap, args.seed) for c in COMPARISONS}
               for s in SCORES}
    verdict = p5_verdict(summary)
    output = {"schema": "captionbench-paraphrase-control/v1", "split": args.split, "prediction": "P5",
              "images": len(set(images)), "pairs": len(pairs),
              "rule": "scripts/passive_paraphrase.py train_pairs; passive, role swap, original on the same image; "
                      "reference metrics use the other four references",
              "interval": "95% cluster bootstrap over images (all pairs of a drawn image are kept), "
                          f"{args.bootstrap} resamples, seed {args.seed}",
              "summary": summary, "p5": verdict, "provenance": provenance(cache),
              "seconds": round(time.perf_counter() - started, 1)}
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "paraphrase.json").write_text(json.dumps(output, indent=1, default=str) + "\n", encoding="utf-8")
    scores_dir = Path(args.scores_dir)
    scores_dir.mkdir(parents=True, exist_ok=True)
    (scores_dir / "paraphrase-scores.json").write_text(json.dumps(
        [{"image_id": p["image_id"], "index": p["index"], **{k: per_kind[k][n] for k in per_kind}}
         for n, p in enumerate(pairs)], indent=1) + "\n", encoding="utf-8")

    lines = ["# Paraphrase control (P5, training references)", "",
             f"{len(pairs)} pairs from {len(set(images))} images. Share of pairs in which the score prefers the "
             "first text to the second. Ties count one half. 95% cluster bootstrap over images.", "",
             "| Score | Passive over swap | Original over swap | Original over passive |", "|---|---|---|---|"]
    for s in SCORES:
        cells = [f"{summary[s][c]['value']:.3f} [{summary[s][c]['ci95'][0]:.3f}, {summary[s][c]['ci95'][1]:.3f}]"
                 for c in COMPARISONS]
        lines.append(f"| {s} | " + " | ".join(cells) + " |")
    lines += ["", "P5 (pre-registered): the passive-over-swap share of F is below 0.70 and that of BERTScore F1 is "
              "below 0.60. Both must hold."]
    for m, part in verdict["parts"].items():
        lines.append(f"- {m}: {part['value']:.3f}, limit {part['limit']:.2f}, {'holds' if part['holds'] else 'missed'}")
    lines.append(f"Result: P5 {'held' if verdict['held'] else 'missed'}.")
    (out / "paraphrase.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
