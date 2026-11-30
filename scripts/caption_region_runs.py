"""Caption images with the trained region-study checkpoints. Nothing is trained.

For each arm and seed the script loads ``best.pt`` from the run folder and the
same visual inputs as ``train_region_decoder.py`` (``arm_inputs``). Then it
writes greedy and three-beam captions in the same file format
(``write_captions``), as ``<output-dir>/<prefix>-region-<arm>[-beam]-s<seed>.jsonl``.

The sealed test run (``docs/sealed-test.md``) uses ``--split test``. Its check
captions the confirmation images again with ``--split val``. The script never
overwrites a caption file.

Example:
    python scripts/caption_region_runs.py --split test --image-ids configs/partition/test-ids.json \
        --cache-dir outputs/sealed-test/cache --prefix test --output-dir outputs/sealed-test
"""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import torch

from captionbench.custom.experiment import load_run, predict_records
from captionbench.custom.region_data import load_region_run, predict_region_records
from captionbench.data import load_manifest

ROOT = Path(__file__).resolve().parents[1]
CACHE_SPLITS = {"val": ("train", "val"), "test": ("test",)}


def _trainer():
    spec = importlib.util.spec_from_file_location("train_region_decoder", ROOT / "scripts" / "train_region_decoder.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main(argv=None):
    trainer = _trainer()
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--manifest", default=str(ROOT / "data" / "flickr8k.jsonl"))
    parser.add_argument("--runs-dir", default=str(ROOT / "outputs" / "region-study" / "runs"))
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--split", choices=list(CACHE_SPLITS), required=True)
    parser.add_argument("--image-ids", required=True)
    parser.add_argument("--prefix", required=True, help="File prefix, for example confirm or test")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--arms", nargs="+", choices=list(trainer.ARMS), default=list(trainer.ARMS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 29, 43])
    parser.add_argument("--beams", type=int, default=3)
    args = parser.parse_args(argv)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    records = [{**row, "sha256": row["image_sha256"]} for row in load_manifest(args.manifest)]
    by_id = {row["image_id"]: row for row in records}
    image_ids = json.loads(Path(args.image_ids).read_text(encoding="utf-8"))
    rows = [by_id[image_id] for image_id in image_ids]
    if len(set(image_ids)) != len(image_ids) or any(row["split"] != args.split for row in rows):
        raise ValueError(f"Every image ID must be unique and in the {args.split} split")
    cached_rows = [row for row in records if row["split"] in CACHE_SPLITS[args.split]]
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    def path_for(model_name):
        path = output / f"{args.prefix}-{model_name}.jsonl"
        if path.exists():
            raise FileExistsError(f"{path} exists. Caption files are never overwritten.")
        return path

    written = {}
    for arm in args.arms:
        inputs, _ = trainer.arm_inputs(arm, args.cache_dir, cached_rows)
        grid = trainer.ARMS[arm]["kind"] == "grid"
        for seed in args.seeds:
            name = f"region-{arm.lower()}-s{seed}"
            run_dir = Path(args.runs_dir) / name
            summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
            digest = hashlib.sha256((run_dir / "best.pt").read_bytes()).hexdigest()
            if digest != summary["checkpoint_sha256"]:
                raise ValueError(f"{run_dir / 'best.pt'} does not match the hash in its summary")
            model, vocab, _ = (load_run if grid else load_region_run)(run_dir, device)
            settings = summary["settings"]
            model_id = (f"CaptionBench region study arm {arm}: {trainer.DESCRIPTIONS[arm]}; decoder from scratch "
                        f"(width {settings['width']}, {settings['layers']} layers, "
                        f"{summary['active_parameters']} active parameters)")
            predict = predict_records if grid else predict_region_records

            def caption(num_beams, model=model, vocab=vocab, predict=predict, inputs=inputs):
                return predict(model, inputs, rows, vocab, device=device, batch_size=64, num_beams=num_beams)

            written.update(trainer.write_captions(caption, rows, path_for, name, arm, seed, args.beams, model_id,
                                                  digest, device))
            print(f"{name}: {len(rows)} images captioned", flush=True)
        del inputs
    print(json.dumps({"files": len(written), "images": len(rows), "split": args.split}))


if __name__ == "__main__":
    main()
