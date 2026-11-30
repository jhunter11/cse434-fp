"""Run the region study: six arms x three seeds in parallel, then score and analyze.

Jobs run in seed order (every arm of seed 17 first), so a complete first
comparison exists early. A finished run (summary.json and both caption files)
is skipped. An unfinished run folder is renamed and trained again, because the
trainer never overwrites a run.

The scorer reads every region caption file, plus optional baseline caption
files (for example released BLIP base and large on the same confirmation
images), and scores them with one scorer in one process. The analysis then
runs, followed by the probes: N3 (``hallucination_proxy.py``) on every scored
caption file, and N1 and N2 (``region_probes.py``) on the trained checkpoints.

Example:
    python scripts/run_region_study.py --work outputs/region-study --cache-dir outputs/region-study/cache \
        --parallel 3 --baselines outputs/study-improve/val-blip-base.jsonl outputs/study-improve/val-blip-large.jsonl
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
ARMS = ("P", "C", "G", "BC", "BG", "BGK", "GR", "GB", "GR4", "GR16", "OC")
DEFAULT_ARMS = ("P", "C", "G", "BC", "BG", "BGK")


def finished(work, arm, seed):
    name = f"region-{arm.lower()}-s{seed}"
    return ((work / "runs" / name / "summary.json").is_file()
            and (work / f"confirm-{name}.jsonl").is_file()
            and (work / f"confirm-region-{arm.lower()}-beam-s{seed}.jsonl").is_file())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--work", required=True)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--manifest", default=str(ROOT / "data" / "flickr8k.jsonl"))
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(DEFAULT_ARMS),
                        help="GR, GB, GR4 and GR16 are control arms; OC is the hybrid arm (docs/region-study.md)")
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 29, 43])
    parser.add_argument("--parallel", type=int, default=3, help="Training processes at once on the GPU")
    parser.add_argument("--baselines", nargs="*", default=[], help="Extra caption files to score with the arms")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--skip-scoring", action="store_true")
    parser.add_argument("--skip-probes", action="store_true", help="Score and analyze, but skip N1, N2, and N3")
    parser.add_argument("--train-args", nargs=argparse.REMAINDER, default=[],
                        help="Passed unchanged to train_region_decoder.py (for example smoke settings)")
    args = parser.parse_args(argv)

    work = Path(args.work).resolve()
    (work / "logs").mkdir(parents=True, exist_ok=True)
    (work / "runs").mkdir(parents=True, exist_ok=True)
    jobs = [(arm, seed) for seed in args.seeds for arm in args.arms if not finished(work, arm, seed)]
    print(f"{len(jobs)} runs to train, {args.parallel} at a time", flush=True)
    running, failures, started = [], [], time.perf_counter()
    while jobs or running:
        while jobs and len(running) < args.parallel:
            arm, seed = jobs.pop(0)
            name = f"region-{arm.lower()}-s{seed}"
            run_dir = work / "runs" / name
            if run_dir.exists():
                stale = run_dir.with_name(f"{name}.interrupted-{time.strftime('%Y%m%d-%H%M%S')}")
                run_dir.rename(stale)
                print(f"Moved an unfinished run folder to {stale.name}", flush=True)
            log = open(work / "logs" / f"{name}.log", "w", encoding="utf-8")
            command = [sys.executable, str(SCRIPTS / "train_region_decoder.py"), "--arm", arm, "--seed", str(seed),
                       "--manifest", args.manifest, "--cache-dir", args.cache_dir, "--work", str(work),
                       *args.train_args]
            process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            running.append((name, process, log, time.perf_counter()))
            print(f"started {name}", flush=True)
        time.sleep(2)
        for item in list(running):
            name, process, log, began = item
            if process.poll() is None:
                continue
            log.close()
            running.remove(item)
            status = "done" if process.returncode == 0 else f"FAILED (exit {process.returncode})"
            print(f"{name}: {status} in {time.perf_counter() - began:.0f}s", flush=True)
            if process.returncode:
                failures.append(name)
    print(f"Training stage finished in {(time.perf_counter() - started) / 60:.1f} minutes", flush=True)
    if failures:
        print(f"Failed runs: {failures}. See {work / 'logs'}.", flush=True)
        raise SystemExit(1)
    if args.skip_scoring:
        return
    patterns = [str(work / "confirm-region-*.jsonl"), *args.baselines]
    results = work / "results"
    results.mkdir(exist_ok=True)
    subprocess.run([sys.executable, str(SCRIPTS / "grounding_gap.py"), "--manifest", args.manifest, "--split", "val",
                    "--image-ids", str(ROOT / "configs" / "partition" / "confirm-ids.json"),
                    "--predictions", *patterns, "--bootstrap-samples", str(args.bootstrap),
                    "--output", str(results / "grounding-gap.json"),
                    "--per-image-output", str(work / "per-image.json")], cwd=ROOT, check=True)
    subprocess.run([sys.executable, str(SCRIPTS / "analyze_region_study.py"), "--work", str(work),
                    "--bootstrap", str(args.bootstrap)], cwd=ROOT, check=True)
    if args.skip_probes:
        return
    # N3: object words that neither the detector nor the references support, for every scored caption file.
    subprocess.run([sys.executable, str(SCRIPTS / "hallucination_proxy.py"), "--manifest", args.manifest,
                    "--image-ids", str(ROOT / "configs" / "partition" / "confirm-ids.json"),
                    "--detections", str(Path(args.cache_dir) / "detections.json"),
                    "--predictions", *patterns, "--per-image", str(work / "per-image.json"),
                    "--bootstrap", str(args.bootstrap), "--output", str(results / "hallucination-proxy.json")],
                   cwd=ROOT, check=True)
    # N1 and N2: inference probes on the trained checkpoints.
    subprocess.run([sys.executable, str(SCRIPTS / "region_probes.py"), "--work", str(work), "--cache-dir",
                    args.cache_dir, "--manifest", args.manifest, "--arms", *args.arms, "--seeds",
                    *map(str, args.seeds), "--bootstrap", str(args.bootstrap)], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
