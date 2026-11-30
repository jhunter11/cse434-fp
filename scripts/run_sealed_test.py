"""Run the sealed test of the region study (docs/sealed-test.md), or its check on the confirmation images.

``--mode check`` proves that the parameterized pipeline reproduces the study on
the 200 confirmation images before any test image goes through it:

1. the cache that ``extract_regions.py`` builds again equals the study cache
   for the confirmation images (grids, packed regions, box labels, detections);
2. captions from the study cache equal the 66 study caption files;
3. captions from the rebuilt cache equal them too;
4. the scorer and the analysis on the captions of step 3 give a file that is
   byte-identical to ``results/region-study/region-study.json``.

``--mode test`` runs the one sealed test: test features, 66 caption files,
the scorer with five cyclic donor shifts, and the analysis. It refuses to run
when a test score exists, because the protocol allows one run only.

``--mode compare`` puts each test contrast next to its confirmation result,
applies the judging rule and the OC claim rule of the protocol, and writes
``results/sealed-test/comparison.json`` and ``comparison.md``. It reads the
aggregate result files, and the test cache for the mean token counts.

Example:
    python scripts/run_sealed_test.py --mode check
    python scripts/run_sealed_test.py --mode test
    python scripts/run_sealed_test.py --mode compare
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
STUDY = ROOT / "outputs" / "region-study"
WORK = ROOT / "outputs" / "sealed-test"
RESULTS = ROOT / "results" / "sealed-test"
ARMS = ("P", "C", "G", "BC", "BG", "BGK", "GR", "GB", "GR4", "GR16", "OC")
SEEDS = (17, 29, 43)
BASELINES = [STUDY.parent / "study-improve" / "val-blip-base.jsonl", STUDY.parent / "study-improve" / "val-blip-large.jsonl"]
SAME_FIELDS = ("image_id", "model", "caption", "model_id", "revision", "generation", "image_sha256")
TEST_IDS_SHA256 = "dcb37c9f44f9c0877c1310abe53203e7f06f720af2db2bb53438697d69988548"


def run(command, log):
    started = time.perf_counter()
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    print("$ " + " ".join(map(str, command)), flush=True)
    subprocess.run([sys.executable, *map(str, command)], cwd=ROOT, env=env, check=True)
    log.append({"command": [Path(sys.executable).name, *map(str, command)],
                "seconds": round(time.perf_counter() - started, 1)})


def caption_names():
    return [f"region-{arm.lower()}{beam}-s{seed}" for arm in ARMS for beam in ("", "-beam") for seed in SEEDS]


def compare_captions(folder, prefix="confirm"):
    """Compare the caption files in ``folder`` with the study files. Returns a list of differences."""
    problems = []
    for name in caption_names():
        ours = [json.loads(line) for line in (folder / f"{prefix}-{name}.jsonl").read_text(encoding="utf-8").splitlines()]
        study = [json.loads(line) for line in (STUDY / f"confirm-{name}.jsonl").read_text(encoding="utf-8").splitlines()]
        if len(ours) != len(study):
            problems.append(f"{name}: {len(ours)} rows against {len(study)}")
            continue
        for a, b in zip(ours, study, strict=True):
            changed = [key for key in SAME_FIELDS if a.get(key) != b.get(key)]
            if changed:
                problems.append(f"{name} {b['image_id']}: {changed}")
    return problems


def compare_caches(new_dir, image_ids):
    import torch

    def load(folder):
        grids = torch.load(folder / "grid-dinov2.pt", map_location="cpu", weights_only=True)["features"]
        regions = torch.load(folder / "regions-dinov2-frcnn.pt", map_location="cpu", weights_only=True)["regions"]
        detections = json.loads((folder / "detections.json").read_text(encoding="utf-8"))
        return grids, regions, detections

    new, old = load(new_dir), load(STUDY / "cache")
    report = {"images": len(image_ids), "grid_equal": 0, "packed_equal": 0, "labels_equal": 0, "detections_equal": 0,
              "grid_max_abs_diff": 0.0, "packed_max_abs_diff": 0.0}
    for image_id in image_ids:
        report["grid_equal"] += bool(torch.equal(new[0][image_id], old[0][image_id]))
        report["packed_equal"] += bool(torch.equal(new[1][image_id]["packed"], old[1][image_id]["packed"]))
        report["labels_equal"] += bool(torch.equal(new[1][image_id]["labels"], old[1][image_id]["labels"]))
        report["detections_equal"] += new[2][image_id] == old[2][image_id]
        report["grid_max_abs_diff"] = max(report["grid_max_abs_diff"],
                                          float((new[0][image_id] - old[0][image_id]).abs().max()))
        report["packed_max_abs_diff"] = max(report["packed_max_abs_diff"], float(
            (new[1][image_id]["packed"] - old[1][image_id]["packed"]).abs().max()))
    return report


def check(log):
    confirm_ids = ROOT / "configs" / "partition" / "confirm-ids.json"
    folder = WORK / "validate"
    cache = folder / "cache"
    if not (cache / "extraction-summary.json").exists():
        run([SCRIPTS / "extract_regions.py", "--manifest", ROOT / "data" / "flickr8k.jsonl",
             "--reference-cache", STUDY / "cache", "--output-dir", cache], log)
    report = {"cache": compare_caches(cache, json.loads(confirm_ids.read_text(encoding="utf-8")))}
    for label, source in (("from-study-cache", STUDY / "cache"), ("from-new-cache", cache)):
        out = folder / label
        if not all((out / f"confirm-{name}.jsonl").exists() for name in caption_names()):
            run([SCRIPTS / "caption_region_runs.py", "--split", "val", "--image-ids", confirm_ids, "--cache-dir", source,
                 "--prefix", "confirm", "--output-dir", out], log)
        report[f"captions_{label}"] = compare_captions(out)
    out = folder / "from-new-cache"
    (out / "results").mkdir(exist_ok=True)
    run([SCRIPTS / "grounding_gap.py", "--manifest", ROOT / "data" / "flickr8k.jsonl", "--split", "val",
         "--image-ids", confirm_ids, "--predictions", out / "confirm-region-*.jsonl", *BASELINES,
         "--bootstrap-samples", "2000", "--output", out / "results" / "grounding-gap.json",
         "--per-image-output", out / "per-image.json"], log)
    run([SCRIPTS / "analyze_region_study.py", "--work", out, "--runs", STUDY / "runs", "--bootstrap", "2000"], log)
    ours = (out / "results" / "region-study.json").read_bytes()
    study = (ROOT / "results" / "region-study" / "region-study.json").read_bytes()
    report["analysis_byte_identical"] = ours == study
    report["passed"] = (report["cache"]["grid_equal"] == report["cache"]["packed_equal"]
                        == report["cache"]["labels_equal"] == report["cache"]["detections_equal"]
                        == report["cache"]["images"]
                        and not report["captions_from-study-cache"] and not report["captions_from-new-cache"]
                        and report["analysis_byte_identical"])
    return report


def test(log):
    scores = WORK / "results" / "grounding-gap.json"
    if scores.exists() or (RESULTS / "region-study-test.json").exists():
        raise SystemExit("A test score exists. The protocol allows one run only (docs/sealed-test.md, stop rule).")
    test_ids = ROOT / "configs" / "partition" / "test-ids.json"
    ids = json.loads(test_ids.read_text(encoding="utf-8"))
    if hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest() != TEST_IDS_SHA256 or ids != sorted(ids):
        raise SystemExit("The test ID list differs from the frozen protocol")
    cache = WORK / "cache"
    if not (cache / "extraction-summary.json").exists():
        run([SCRIPTS / "extract_regions.py", "--manifest", ROOT / "data" / "flickr8k.jsonl", "--split", "test",
             "--reference-cache", STUDY / "cache", "--output-dir", cache], log)
    present = [name for name in caption_names() if (WORK / f"test-{name}.jsonl").exists()]
    if present and len(present) != len(caption_names()):
        raise SystemExit(f"{len(present)} of 66 test caption files exist. Record the crash, then remove them by hand.")
    if not present:
        run([SCRIPTS / "caption_region_runs.py", "--split", "test", "--image-ids", test_ids, "--cache-dir", cache,
             "--prefix", "test", "--output-dir", WORK], log)
    scores.parent.mkdir(parents=True, exist_ok=True)
    run([SCRIPTS / "grounding_gap.py", "--manifest", ROOT / "data" / "flickr8k.jsonl", "--split", "test",
         "--image-ids", test_ids, "--predictions", WORK / "test-region-*.jsonl", "--bootstrap-samples", "2000",
         "--output", scores, "--per-image-output", WORK / "per-image.json"], log)
    gap = json.loads(scores.read_text(encoding="utf-8"))
    if gap["image_ids_sha256"] != TEST_IDS_SHA256 or gap["image_count"] != 1000 or len(gap["prediction_files"]) != 66:
        raise SystemExit("The scored images or files differ from the protocol. Stop and report.")
    RESULTS.mkdir(parents=True, exist_ok=True)
    run([SCRIPTS / "analyze_region_study.py", "--work", WORK, "--runs", STUDY / "runs", "--bootstrap", "2000",
         "--gap", scores, "--per-image", WORK / "per-image.json",
         "--output-json", RESULTS / "region-study-test.json", "--output-md", RESULTS / "region-study-test.md",
         "--status", "sealed test (test1000, scored once; protocol docs/sealed-test.md)",
         "--multiplicity", "no multiplicity correction; docs/sealed-test.md names the primary contrasts",
         "--title", "# Region study results (sealed test, test1000)"], log)
    shutil.copyfile(scores, RESULTS / "grounding-gap-test.json")
    summary = json.loads((cache / "extraction-summary.json").read_text(encoding="utf-8"))
    return {"image_ids_sha256": gap["image_ids_sha256"], "extraction": summary,
            "caption_files_sha256": {name: hashlib.sha256((WORK / f"test-{name}.jsonl").read_bytes()).hexdigest()
                                     for name in caption_names()}}


def label(confirm, test_result):
    """The judging rule of docs/sealed-test.md, fixed before the run."""
    confirm_low, confirm_high = confirm["ci95"]
    low, high = test_result["ci95"]
    test_excludes = low > 0 or high < 0
    if confirm_low > 0 or confirm_high < 0:
        if (test_result["difference"] > 0) != (confirm["difference"] > 0):
            return "Reversed"
        return "Held" if test_excludes else "Weakened"
    return "New effect" if test_excludes else "Still no effect"


def token_counts():
    """Mean visual tokens per test image for BG, OC and GR, from the test cache (descriptive only)."""
    import importlib.util

    sys.path.insert(0, str(ROOT / "src"))
    from captionbench.data import load_manifest

    spec = importlib.util.spec_from_file_location("train_region_decoder", SCRIPTS / "train_region_decoder.py")
    trainer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trainer)
    rows = [{**row, "sha256": row["image_sha256"]} for row in load_manifest(ROOT / "data" / "flickr8k.jsonl")
            if row["split"] == "test"]
    counts = {}
    for arm in ("BG", "OC", "GR"):
        regions, _ = trainer.arm_inputs(arm, WORK / "cache", rows)
        values = [float(item["packed"][:, -1].sum()) for item in regions.values()]
        counts[arm] = sum(values) / len(values)
    return counts


def compare():
    """Put each test result next to its confirmation result and apply the judging rule."""
    confirm = json.loads((ROOT / "results" / "region-study" / "region-study.json").read_text(encoding="utf-8"))
    sealed = json.loads((RESULTS / "region-study-test.json").read_text(encoding="utf-8"))
    before = {(c["contrast"], c["decode"], c["metric"]): c for c in confirm["contrasts"]}
    rows = []
    for item in sealed["contrasts"]:
        old = before[(item["contrast"], item["decode"], item["metric"])]
        rows.append({"contrast": item["contrast"], "decode": item["decode"], "metric": item["metric"],
                     "test": item["difference"], "test_ci95": item["ci95"],
                     "test_seeds_same_sign": item["seeds_same_sign"],
                     "confirm": old["difference"], "confirm_ci95": old["ci95"], "label": label(old, item)})
    oc = next(r for r in rows if r["contrast"] == "OC - GR" and r["decode"] == "greedy" and r["metric"] == "cider_d")
    means = {key: {metric: {"test": sealed["table"][key][metric]["mean"], "confirm": confirm["table"][key][metric]["mean"]}
                   for metric in ("cider_d", "meteor", "clipscore", "bleu4_corpus")}
             for key in sealed["table"]}
    result = {"schema": "captionbench-sealed-test-comparison/v1", "rule": "docs/sealed-test.md, 'How each finding is judged'",
              "contrasts": rows, "arm_means": means,
              "oc_claim": {"rule": "lower end of the OC - GR CIDEr-D interval (greedy) above -0.04",
                           "test_ci95": oc["test_ci95"], "claim_holds": oc["test_ci95"][0] > -0.04},
              "test_tokens_mean": token_counts()}
    (RESULTS / "comparison.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    lines = ["# Sealed test against confirmation", "",
             "| Contrast | Decode | Metric | Test | Test 95% CI | Confirmation | Confirmation 95% CI | Label |",
             "|---|---|---|---:|---|---:|---|---|"]
    for r in rows:
        lines.append(f"| {r['contrast']} | {r['decode']} | {r['metric']} | {r['test']:+.3f} | "
                     f"[{r['test_ci95'][0]:+.3f}, {r['test_ci95'][1]:+.3f}] | {r['confirm']:+.3f} | "
                     f"[{r['confirm_ci95'][0]:+.3f}, {r['confirm_ci95'][1]:+.3f}] | {r['label']} |")
    lines += ["", f"OC claim rule: test interval {oc['test_ci95'][0]:+.3f} to {oc['test_ci95'][1]:+.3f}; "
              f"claim {'holds' if result['oc_claim']['claim_holds'] else 'does not hold'}."]
    (RESULTS / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"oc_claim": result["oc_claim"], "test_tokens_mean": result["test_tokens_mean"],
            "labels": {name: sum(r["label"] == name for r in rows) for name in
                       ("Held", "Weakened", "Reversed", "Still no effect", "New effect")}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--mode", choices=["check", "test", "compare"], required=True)
    args = parser.parse_args(argv)
    if args.mode == "compare":
        print(json.dumps(compare(), indent=1))
        return
    started, log = time.perf_counter(), []
    report = check(log) if args.mode == "check" else test(log)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    record = {"mode": args.mode, "commit": commit, "seconds": round(time.perf_counter() - started, 1),
              "steps": log, "report": report}
    target = (WORK / "validate" / "check-report.json") if args.mode == "check" else (RESULTS / "run-log.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in record.items() if key != "steps"}, indent=1)[:4000])
    if args.mode == "check" and not report["passed"]:
        raise SystemExit("The check failed. Do not run the test.")


if __name__ == "__main__":
    main()
