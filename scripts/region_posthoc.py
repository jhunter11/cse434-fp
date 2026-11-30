"""Post hoc check of the main region-study result: why do box arms score below grid arms?

This analysis was written after the results were known, so it explains and does
not test. It uses existing files only and trains nothing. Two candidate reasons:

1. Few boxes. An image with few detected boxes gives a box arm little to read
   besides the coarse whole-view region. If this matters, the gap between the box
   arm and the grid arm grows as the number of boxes falls.
2. Missing scene. The COCO detector has no classes for scenes and surfaces (grass,
   water, snow, street). Flickr8k references often name them. If this matters, box
   arms name the scene words of the references less often than grid arms.

Inputs: ``<work>/per-image.json`` (from the scorer), the caption files, the
region cache detections, and the manifest. Output: ``<work>/results/posthoc.json``.

Example:
    python scripts/region_posthoc.py --work outputs/region-study --cache-dir outputs/region-study/cache
"""

import argparse
import json
import random
import re
import statistics
from pathlib import Path

from captionbench.data import load_manifest, read_jsonl

ROOT = Path(__file__).resolve().parents[1]
PAIRS = [("BC", "C"), ("BG", "G")]
SCENE = {
    "grass": "grass", "grassy": "grass", "lawn": "grass", "field": "field", "fields": "field",
    "water": "water", "lake": "water", "river": "water", "ocean": "water", "sea": "water", "pool": "water",
    "waves": "water", "wave": "water", "stream": "water", "pond": "water", "beach": "beach", "sand": "beach",
    "sandy": "beach", "shore": "beach", "snow": "snow", "snowy": "snow", "street": "street", "road": "street",
    "sidewalk": "street", "city": "street", "park": "park", "playground": "park", "yard": "park",
    "mountain": "mountain", "mountains": "mountain", "hill": "mountain", "hillside": "mountain",
    "rocks": "rock", "rock": "rock", "rocky": "rock", "cliff": "rock", "forest": "forest", "woods": "forest",
    "trees": "forest", "dirt": "dirt", "mud": "dirt", "muddy": "dirt", "stage": "stage", "track": "track",
    "fountain": "fountain", "wall": "wall", "building": "building", "buildings": "building",
}
TOKEN = re.compile(r"[a-z]+")


def scenes(text):
    return {SCENE[token] for token in TOKEN.findall(text.lower()) if token in SCENE}


def bootstrap(values, samples, seed):
    generator = random.Random(seed)
    draws = sorted(statistics.fmean(generator.choices(values, k=len(values))) for _ in range(samples))
    return [draws[int(0.025 * samples)], draws[int(0.975 * samples) - 1]]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--work", required=True)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--manifest", default=str(ROOT / "data" / "flickr8k.jsonl"))
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 29, 43])
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261130)
    args = parser.parse_args(argv)

    work = Path(args.work)
    per_image = json.loads((work / "per-image.json").read_text(encoding="utf-8"))
    scores = {}
    for row in per_image:
        scores.setdefault(row["model"], {})[row["image_id"]] = row
    image_ids = sorted(scores[f"region-c-s{args.seeds[0]}"])
    detections = json.loads((Path(args.cache_dir) / "detections.json").read_text(encoding="utf-8"))
    boxes = {i: len(detections[i]["labels"]) for i in image_ids}
    manifest = {row["image_id"]: row for row in load_manifest(args.manifest)}

    def seed_mean(arm, metric, image_id):
        return statistics.fmean(scores[f"region-{arm.lower()}-s{seed}"][image_id][metric] for seed in args.seeds)

    # 1. The box-minus-grid difference by number of detected boxes.
    groups = {"0-2 boxes": [i for i in image_ids if boxes[i] <= 2],
              "3-6 boxes": [i for i in image_ids if 3 <= boxes[i] <= 6],
              "7-16 boxes": [i for i in image_ids if boxes[i] >= 7]}
    by_boxes = {}
    for first, second in PAIRS:
        for metric in ("cider_d", "clipscore"):
            entry = {}
            for group, ids in groups.items():
                differences = [seed_mean(first, metric, i) - seed_mean(second, metric, i) for i in ids]
                entry[group] = {"images": len(ids), "difference": statistics.fmean(differences),
                                "ci95": bootstrap(differences, args.bootstrap, args.seed)}
            by_boxes[f"{first} - {second} {metric}"] = entry

    # 2. Scene words: of the scene types that two or more references name, the share each caption names.
    wanted = {}
    for image_id in image_ids:
        counts = {}
        for reference in manifest[image_id]["references"]:
            for scene in scenes(reference):
                counts[scene] = counts.get(scene, 0) + 1
        wanted[image_id] = {scene for scene, count in counts.items() if count >= 2}
    scene_ids = [i for i in image_ids if wanted[i]]
    recall = {}
    for arm in ("P", "C", "G", "BC", "BG", "BGK"):
        per_seed = []
        per_image_recall = {i: [] for i in scene_ids}
        for seed in args.seeds:
            captions = {row["image_id"]: row["caption"]
                        for row in read_jsonl(work / f"confirm-region-{arm.lower()}-s{seed}.jsonl")}
            values = {i: len(scenes(captions[i]) & wanted[i]) / len(wanted[i]) for i in scene_ids}
            per_seed.append(statistics.fmean(values.values()))
            for i in scene_ids:
                per_image_recall[i].append(values[i])
        recall[arm] = {"per_seed": per_seed, "mean": statistics.fmean(per_seed),
                       "per_image": {i: statistics.fmean(v) for i, v in per_image_recall.items()}}
    scene_contrasts = {}
    for first, second in PAIRS:
        differences = [recall[first]["per_image"][i] - recall[second]["per_image"][i] for i in scene_ids]
        scene_contrasts[f"{first} - {second}"] = {"difference": statistics.fmean(differences),
                                                  "ci95": bootstrap(differences, args.bootstrap, args.seed)}
    result = {"schema": "captionbench-region-posthoc/v1",
              "status": "post hoc, written after the results; explains, does not test",
              "greedy_decoding": True, "seeds": args.seeds,
              "box_count_groups": {group: len(ids) for group, ids in groups.items()},
              "difference_by_box_count": by_boxes,
              "scene_images": len(scene_ids),
              "scene_rule": "scene types that 2 or more of the 5 references name; share named by the caption",
              "scene_recall": {arm: {k: v for k, v in entry.items() if k != "per_image"} for arm, entry in recall.items()},
              "scene_contrasts": scene_contrasts}
    (work / "results").mkdir(exist_ok=True)
    (work / "results" / "posthoc.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({key: result[key] for key in ("box_count_groups", "difference_by_box_count", "scene_images",
                                                   "scene_recall", "scene_contrasts")}, indent=1))


if __name__ == "__main__":
    main()
