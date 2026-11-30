"""Role swap on the grammatical swaps only (pre-registered in docs/role-swap-grammar.md).

The role-swap rule swaps two entity words. Some swaps break the sentence form, for
example "Two dog watch a men" or "a poodle man". A score can
then prefer the original for its form, not for who does what. This script scores
the same 199 pairs as ``role_swap_check.py`` with the nine scores of
``stage4_scoring.py``, and reports the share that prefers the original on all
pairs and on the pairs whose swap a reader labelled grammatical.

The labels are a local file, outside git, because they sit next to Flickr8k text:
``outputs/role-swap-grammar/labels.json``, a list of 199 objects
``{"index", "image_id", "grammatical"}`` in the order of the pairs.

Example:
    python scripts/role_swap_subset.py
"""

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from role_swap_check import cluster_bootstrap, role_swap  # noqa: E402
from stage4_scoring import SCORES, new_cache, score_set, win  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PREDICTIONS = {"R1": "CLIPScore below 0.75 on the grammatical subset",
               "R2": "F at 0.85 or more on the grammatical subset",
               "R3": "F minus CLIPScore above 0.10 on the grammatical subset"}


def pairs_of(rows):
    """The 199 role-swap pairs of the validation references, in the order of role_swap_check.py."""
    out = []
    for row in rows:
        for index, reference in enumerate(row["references"]):
            result = role_swap(reference)
            if result and result[0] != result[1]:
                out.append({"image_id": row["image_id"], "image_path": row["image_path"], "original": result[0],
                            "swapped": result[1], "others": [r for j, r in enumerate(row["references"]) if j != index]})
    return out


def shares(wins, images, keep, samples, seed):
    w = [x for x, k in zip(wins, keep, strict=True) if k]
    c = [x for x, k in zip(images, keep, strict=True) if k]
    return {"value": statistics.fmean(w), "ci95": cluster_bootstrap(w, c, samples, seed), "pairs": len(w),
            "images": len(set(c))}


def verdicts(subset):
    clip, fusion = subset["clipscore"]["value"], subset["fusion"]["value"]
    return {"R1": clip < 0.75, "R2": fusion >= 0.85, "R3": fusion - clip > 0.10}


def main(argv=None):
    from captionbench.data import load_manifest

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--manifest", default=str(ROOT / "data" / "flickr8k.jsonl"))
    parser.add_argument("--labels", default=str(ROOT / "outputs" / "role-swap-grammar" / "labels.json"))
    parser.add_argument("--output-dir", default=str(ROOT / "results" / "metric-panel"))
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261130)
    args = parser.parse_args(argv)

    rows = [row for row in load_manifest(args.manifest) if row["split"] == "val"]
    pairs = pairs_of(rows)
    labels = json.loads(Path(args.labels).read_text(encoding="utf-8"))
    if len(pairs) != 199 or len(labels) != len(pairs):
        raise SystemExit(f"Expected 199 pairs and 199 labels, got {len(pairs)} and {len(labels)}")
    for n, (pair, label) in enumerate(zip(pairs, labels, strict=True)):
        if label["index"] != n or label["image_id"] != pair["image_id"]:
            raise SystemExit(f"Label {n} does not match pair {n}")
    keep_all = [True] * len(pairs)
    keep = [bool(label["grammatical"]) for label in labels]
    images = [pair["image_id"] for pair in pairs]

    cache = new_cache()
    scored = {kind: score_set([{"image_path": p["image_path"], "candidate": p[kind], "references": p["others"]}
                               for p in pairs], cache) for kind in ("original", "swapped")}
    wins = {s: [win(a[s], b[s]) for a, b in zip(scored["original"], scored["swapped"], strict=True)] for s in SCORES}
    full = {s: shares(wins[s], images, keep_all, args.bootstrap, args.seed) for s in SCORES}
    subset = {s: shares(wins[s], images, keep, args.bootstrap, args.seed) for s in SCORES}
    result = {"schema": "captionbench-role-swap-grammar/v1", "protocol": "docs/role-swap-grammar.md",
              "status": "exploratory (validation references)", "pairs": len(pairs), "grammatical": sum(keep),
              "labels": "local file, outside git; labelled before any per-pair score existed",
              "interval": f"95% cluster bootstrap over images, {args.bootstrap} resamples, seed {args.seed}",
              "all_pairs": full, "grammatical_pairs": subset, "predictions": PREDICTIONS,
              "verdicts": verdicts(subset)}
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "role-swap-grammar.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    lines = ["# Role swap on grammatical swaps (validation references)", "",
             f"{sum(keep)} of {len(pairs)} swapped sentences were labelled grammatical. Share of pairs in which the "
             "score prefers the original. Ties count one half. 95% cluster bootstrap over images.", "",
             "| Score | All pairs | Grammatical pairs |", "|---|---|---|"]
    for s in SCORES:
        a, g = full[s], subset[s]
        lines.append(f"| {s} | {a['value']:.3f} [{a['ci95'][0]:.3f}, {a['ci95'][1]:.3f}] | "
                     f"{g['value']:.3f} [{g['ci95'][0]:.3f}, {g['ci95'][1]:.3f}] |")
    lines += [""] + [f"- {k} ({PREDICTIONS[k]}): {'held' if v else 'missed'}" for k, v in result["verdicts"].items()]
    (out / "role-swap-grammar.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
