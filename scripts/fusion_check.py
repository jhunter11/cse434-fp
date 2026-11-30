"""Fusion check: does z(CLIPScore) + z(BERTScore F1) catch all three kinds of wrong caption?

The rule and the success rule are pre-registered in ``docs/metric-study.md``
("Fusion"). This script:

1. scores CLIPScore, BERTScore F1, and RefCLIPScore for every item of the three
   panel tests (own image, object swap, role swap);
2. fixes the z statistics on the own-image captions of the 18 decoder runs;
3. reports the share of pairs where each score prefers the correct side, with the
   same grouping and bootstrap as ``metric_panel.py`` and ``role_swap_check.py``.

The single-metric values must reproduce the panel. That is the check that the
pairs are the same.

Every result uses the confirmation images and validation references, so every
result is exploratory.

Example:
    python scripts/fusion_check.py --work outputs/region-study --output-dir results/metric-panel
"""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from metric_panel import GROUPS, SHIFTS, bootstrap, win  # noqa: E402
from role_swap_check import cluster_bootstrap, role_swap  # noqa: E402

from captionbench.clipscore import CLIP_PREFIX, clipscore  # noqa: E402
from captionbench.data import load_manifest, read_jsonl  # noqa: E402
from captionbench.semantic import semantic_scores  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SCORES = ("clipscore", "bertscore_f1", "refclipscore", "fusion")
BEST_SINGLE = {"own_image": 0.973, "object_swap": 0.814, "role_swap": 0.920}
MARGIN = 0.02


def text_vectors(cache, texts, batch_size=64):
    """CLIP text vectors (unit length) for ``texts`` with the CLIPScore prefix, kept in the CLIPScore cache."""
    import torch

    processor, model, store = cache["processor"], cache["model"], cache["texts"]
    device = next(model.parameters()).device
    keys = list(dict.fromkeys(CLIP_PREFIX + t for t in texts))
    missing = [k for k in keys if k not in store]
    with torch.inference_mode():
        for start in range(0, len(missing), batch_size):
            batch = missing[start:start + batch_size]
            tokens = processor(text=batch, return_tensors="pt", padding=True, truncation=True,
                               max_length=77).to(device)
            output = model.get_text_features(**tokens)
            output = output if isinstance(output, torch.Tensor) else output.pooler_output
            store.update(zip(batch, torch.nn.functional.normalize(output.float(), dim=-1), strict=True))
    return {t: store[CLIP_PREFIX + t] for t in texts}


def score_items(items, cache, semantic_cache):
    """Each item: key, image_path, caption, references. Returns {key: {clipscore, bertscore_f1, refclipscore}}."""
    keys = [item["key"] for item in items]
    clip, _ = clipscore({item["key"]: item["image_path"] for item in items},
                        {"c": {item["key"]: item["caption"] for item in items}}, cache=cache)
    semantic, _ = semantic_scores([item["caption"] for item in items], [item["references"] for item in items],
                                  cache=semantic_cache)
    vectors = text_vectors(cache, list({t for item in items for t in [item["caption"], *item["references"]]}))
    result = {}
    for key, item, sem in zip(keys, items, semantic, strict=True):
        c = clip["c"][key]
        ref = max(0.0, max(float((vectors[item["caption"]] * vectors[r]).sum()) for r in item["references"]))
        result[key] = {"clipscore": c, "bertscore_f1": sem["bertscore_f1"],
                       "refclipscore": 2 * c * ref / (c + ref) if c + ref > 0 else 0.0}
    return result


def best_single_from(panel_path, role_swap_path):
    """Best of the seven panel metrics on each test, unrounded, from a metric-panel JSON and a role-swap JSON."""
    panel = json.loads(Path(panel_path).read_text(encoding="utf-8"))["summary"]
    role = json.loads(Path(role_swap_path).read_text(encoding="utf-8"))["summary"]
    return {"own_image": max(e["value"] for e in panel["own_image_preference"]["all decoders"].values()),
            "object_swap": max(e["value"] for e in panel["object_swap_preference"]["all decoders"].values()),
            "role_swap": max(e["prefers_original"] for e in role.values())}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--work", help="study folder; the default caption and probe folders come from it")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--split", default="val", help="manifest split of the images and references (default val)")
    parser.add_argument("--captions-dir", help="folder of the caption files (default: --work)")
    parser.add_argument("--captions-prefix", default="confirm-", help="caption file name is <prefix><run>.jsonl")
    parser.add_argument("--probes-dir", help="folder of the <run>-swap1.jsonl files (default: <work>/probes)")
    parser.add_argument("--z-stats", help="fusion.json whose z_stats are used as they are (default: compute them "
                                          "on the own-image captions of this run)")
    parser.add_argument("--best-single-from", nargs=2, metavar=("PANEL_JSON", "ROLE_SWAP_JSON"),
                        help="take the best single values from these files (default: the confirmation values)")
    parser.add_argument("--status", default="exploratory (confirmation images, validation references)")
    parser.add_argument("--title", default="Fusion check (exploratory)")
    parser.add_argument("--manifest", default=str(ROOT / "data" / "flickr8k.jsonl"))
    parser.add_argument("--image-ids", default=str(ROOT / "configs" / "partition" / "confirm-ids.json"))
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 29, 43])
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261130)
    args = parser.parse_args(argv)

    started = time.perf_counter()
    if not args.work and not (args.captions_dir and args.probes_dir):
        parser.error("give --work, or both --captions-dir and --probes-dir")
    work = Path(args.work) if args.work else None
    captions_dir = Path(args.captions_dir) if args.captions_dir else work
    probes_dir = Path(args.probes_dir) if args.probes_dir else work / "probes"
    best_single = best_single_from(*args.best_single_from) if args.best_single_from else BEST_SINGLE
    image_ids = sorted(json.loads(Path(args.image_ids).read_text(encoding="utf-8")))
    val = [row for row in load_manifest(args.manifest) if row["split"] == args.split]
    by_id = {row["image_id"]: row for row in val}
    runs = [f"region-{arm.lower()}-s{seed}" for arms in GROUPS.values() for arm in arms for seed in args.seeds]
    cache, semantic_cache = {}, {}

    # Own image and donors.
    captions = {run: {row["image_id"]: row["caption"]
                      for row in read_jsonl(captions_dir / f"{args.captions_prefix}{run}.jsonl")} for run in runs}
    position = {i: n for n, i in enumerate(image_ids)}
    items = []
    for run in runs:
        for i in image_ids:
            for shift in (0, *SHIFTS):
                d = image_ids[(position[i] + shift) % len(image_ids)]
                items.append({"key": (run, i, shift), "image_path": by_id[d]["image_path"],
                              "caption": captions[run][i], "references": by_id[d]["references"]})
    own = score_items(items, cache, semantic_cache)
    print(f"own image scored in {time.perf_counter() - started:.0f}s", flush=True)

    # z statistics, fixed on the own-image decoder captions (shift 0).
    if args.z_stats:
        fixed = json.loads(Path(args.z_stats).read_text(encoding="utf-8"))["z_stats"]
        stats = {m: (fixed[m]["mean"], fixed[m]["sd"]) for m in ("clipscore", "bertscore_f1")}
    else:
        base = [v for (run, i, shift), v in own.items() if shift == 0]
        stats = {m: (statistics.fmean(v[m] for v in base), statistics.pstdev(v[m] for v in base))
                 for m in ("clipscore", "bertscore_f1")}

    def fuse(entry):
        entry["fusion"] = sum((entry[m] - mean) / sd for m, (mean, sd) in stats.items())
        return entry

    for entry in own.values():
        fuse(entry)

    # Object swap (N1-changed captions).
    swap_items = []
    for run in runs:
        for row in read_jsonl(probes_dir / f"{run}-swap1.jsonl"):
            i = row["image_id"]
            if i in captions[run] and row["caption"] != captions[run][i]:
                swap_items.append({"key": (run, i), "image_path": by_id[i]["image_path"],
                                   "caption": row["caption"], "references": by_id[i]["references"]})
    swapped = {k: fuse(v) for k, v in score_items(swap_items, cache, semantic_cache).items()}
    print(f"object swap scored in {time.perf_counter() - started:.0f}s", flush=True)

    # Role swap.
    pairs = []
    for row in val:
        for index, reference in enumerate(row["references"]):
            result = role_swap(reference)
            if result and result[0] != result[1]:
                others = [r for j, r in enumerate(row["references"]) if j != index]
                pairs.append((row, index, result, others))
    role_items = [{"key": (n, side), "image_path": row["image_path"], "caption": result[k],
                   "references": others}
                  for n, (row, index, result, others) in enumerate(pairs) for k, side in enumerate(("orig", "swap"))]
    roles = {k: fuse(v) for k, v in score_items(role_items, cache, semantic_cache).items()}
    print(f"role swap scored in {time.perf_counter() - started:.0f}s", flush=True)

    summary = {}
    groups = {"all decoders": runs}
    for score in SCORES:
        per_image = {}
        for run in groups["all decoders"]:
            for i in image_ids:
                w = statistics.fmean(win(own[(run, i, 0)][score], own[(run, i, s)][score]) for s in SHIFTS)
                per_image.setdefault(i, []).append(w)
        values = [statistics.fmean(v) for v in per_image.values()]
        own_entry = {"value": statistics.fmean(values), "ci95": bootstrap(values, args.bootstrap, args.seed),
                     "images": len(values)}
        per_image = {}
        for run, i in swapped:
            per_image.setdefault(i, []).append(win(own[(run, i, 0)][score], swapped[(run, i)][score]))
        values = [statistics.fmean(v) for v in per_image.values()]
        swap_entry = {"value": statistics.fmean(values), "ci95": bootstrap(values, args.bootstrap, args.seed),
                      "images": len(values), "pairs": len(swapped)}
        wins = [win(roles[(n, "orig")][score], roles[(n, "swap")][score]) for n in range(len(pairs))]
        role_entry = {"value": statistics.fmean(wins), "pairs": len(wins),
                      "ci95": cluster_bootstrap(wins, [p[0]["image_id"] for p in pairs], args.bootstrap, args.seed)}
        summary[score] = {"own_image": own_entry, "object_swap": swap_entry, "role_swap": role_entry}

    verdict = {test: {"fusion": summary["fusion"][test]["value"], "best_single": best,
                      "passes": summary["fusion"][test]["value"] >= best - MARGIN}
               for test, best in best_single.items()}
    output = {"schema": "captionbench-fusion/v1", "status": args.status,
              "rule": "z(clipscore) + z(bertscore_f1), z fixed on own-image decoder captions",
              "z_stats": {m: {"mean": mean, "sd": sd} for m, (mean, sd) in stats.items()},
              "success_rule": f"fusion within {MARGIN} of the best single panel metric on every test",
              "summary": summary, "verdict": verdict,
              "catches_all_three": all(v["passes"] for v in verdict.values()),
              "seconds": round(time.perf_counter() - started, 1)}
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "fusion.json").write_text(json.dumps(output, indent=1) + "\n", encoding="utf-8")
    names = {"clipscore": "CLIPScore", "bertscore_f1": "BERTScore F1", "refclipscore": "RefCLIPScore",
             "fusion": "Fusion z(CLIP) + z(BERT)"}
    lines = [f"# {args.title}", "",
             "Share of pairs where the score prefers the correct side (0.5 = blind). Ties count one half. "
             "95% bootstrap intervals over images.", "",
             "| Score | Own image | Object swap | Role swap |", "|---|---|---|---|"]
    for score in SCORES:
        cells = [f"{e['value']:.3f} [{e['ci95'][0]:.3f}, {e['ci95'][1]:.3f}]"
                 for e in (summary[score][t] for t in ("own_image", "object_swap", "role_swap"))]
        lines.append(f"| {names[score]} | " + " | ".join(cells) + " |")
    lines += ["", f"Success rule (pre-registered): fusion within {MARGIN} of the best single panel metric "
              f"on every test. Result: {'passes' if output['catches_all_three'] else 'fails'}.", ""]
    for test, v in verdict.items():
        lines.append(f"- {test}: fusion {v['fusion']:.3f}, best single {v['best_single']:.3f}, "
                     f"{'pass' if v['passes'] else 'fail'}")
    (out / "fusion.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
