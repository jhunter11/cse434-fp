"""N3: count caption object words that neither the detector nor the references support.

This is a CHAIR-style proxy (Rohrbach et al., EMNLP 2018). CHAIR checks caption
objects against human COCO annotations. Flickr8k has no object annotations, so
this script checks them against two weaker sources:

* the frozen COCO detector's classes for the image (score >= 0.3, from
  ``extract_regions.py``), and
* the classes that the five reference captions name.

Each caption and reference goes through ``captionbench.coco_words.class_mentions``.
A caption class is "unsupported" when neither source has it. The detector misses
objects and the references omit objects, so an unsupported class is a candidate
error, not a proven one. The script therefore also scores each human reference
against the detector and the other four references. That rate is the noise floor
of the proxy. It uses four references instead of five, so it is a little high.

Outputs per caption file:

* ``chair_i``: unsupported class mentions / all class mentions;
* ``chair_s``: captions with an unsupported class / all captions;
* the same two rates against the references only and against the detector only;
* ``agreed_recall``: of the classes that the detector and the references agree on,
  the share that the caption names;
* with ``--per-image`` (from ``grounding_gap.py --per-image-output``): the mean
  per-image grounding gap of captions with and without an unsupported class, and
  the Spearman correlation between the per-image unsupported rate and the gap.

Every result on the confirmation images is exploratory.

Example:
    python scripts/hallucination_proxy.py --manifest data/flickr8k.jsonl \
        --image-ids configs/partition/confirm-ids.json \
        --detections outputs/region-study/cache/detections.json \
        --predictions outputs/study-improve/val-blip-base.jsonl outputs/study-improve/val-blip-large.jsonl \
        --output outputs/region-study/results/hallucination-proxy.json
"""

import argparse
import glob
import json
import random
import statistics
from pathlib import Path

from captionbench.coco_words import class_mentions
from captionbench.data import load_manifest, read_jsonl

GAP_METRICS = ("clipscore", "cider_d")


def rates(mentions, supports):
    """CHAIR-style rates for lists of caption class sets and their support sets."""
    total = sum(len(m) for m in mentions)
    unsupported = [m - s for m, s in zip(mentions, supports, strict=True)]
    return {"chair_i": sum(len(u) for u in unsupported) / total if total else None,
            "chair_s": sum(bool(u) for u in unsupported) / len(mentions) if mentions else None}


def bootstrap_difference(first, second, samples, seed):
    """Percentile interval of mean(first) - mean(second), resampling each group."""
    if not first or not second:
        return None
    generator = random.Random(seed)
    draws = sorted(statistics.fmean(generator.choices(first, k=len(first)))
                   - statistics.fmean(generator.choices(second, k=len(second))) for _ in range(samples))
    return [draws[int(0.025 * samples)], draws[int(0.975 * samples) - 1]]


def spearman(xs, ys):
    from scipy.stats import spearmanr
    if len(set(xs)) < 2 or len(set(ys)) < 2:
        return None
    result = spearmanr(xs, ys)
    return {"rho": float(result.statistic), "p_value": float(result.pvalue), "n": len(xs)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--split", choices=["val"], default="val", help="Test images stay sealed")
    parser.add_argument("--image-ids", required=True)
    parser.add_argument("--detections", required=True)
    parser.add_argument("--predictions", nargs="+", required=True)
    parser.add_argument("--per-image", help="per-image.json from grounding_gap.py, with *_mismatched fields")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261130)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)

    image_ids = sorted(json.loads(Path(args.image_ids).read_text(encoding="utf-8")))
    by_id = {row["image_id"]: row for row in load_manifest(args.manifest) if row["split"] == args.split}
    missing = [image_id for image_id in image_ids if image_id not in by_id]
    if missing:
        raise ValueError(f"{len(missing)} image IDs are not in the {args.split} split")
    detections = json.loads(Path(args.detections).read_text(encoding="utf-8"))
    detected = {image_id: set(detections[image_id]["labels"]) for image_id in image_ids}
    references = {image_id: [class_mentions(text) for text in by_id[image_id]["references"]] for image_id in image_ids}
    named = {image_id: set().union(*references[image_id]) for image_id in image_ids}
    agreed = {image_id: detected[image_id] & named[image_id] for image_id in image_ids}

    # Noise floor: each reference against the detector and the other four references.
    floor_mentions, floor_union, floor_refs = [], [], []
    for image_id in image_ids:
        for index, mention in enumerate(references[image_id]):
            others = set().union(*(m for j, m in enumerate(references[image_id]) if j != index))
            floor_mentions.append(mention)
            floor_union.append(others | detected[image_id])
            floor_refs.append(others)
    floor = {"against_detector_and_references": rates(floor_mentions, floor_union),
             "against_references_only": rates(floor_mentions, floor_refs),
             "captions": len(floor_mentions), "note": "each reference against the detector and the other 4 references"}

    gaps = {}
    if args.per_image:
        for row in json.loads(Path(args.per_image).read_text(encoding="utf-8")):
            for metric in GAP_METRICS:
                if row.get(metric) is not None and row.get(f"{metric}_mismatched") is not None:
                    gaps.setdefault(row["model"], {}).setdefault(metric, {})[row["image_id"]] = (
                        row[metric] - row[f"{metric}_mismatched"])

    paths = sorted({path for pattern in args.predictions for path in glob.glob(pattern)})
    captions = {}
    for path in paths:
        for row in read_jsonl(path):
            if row["image_id"] in by_id and row["image_id"] in set(image_ids):
                captions.setdefault(row["model"], {})[row["image_id"]] = row["caption"]
    results = {}
    for model, by_image in sorted(captions.items()):
        if set(by_image) != set(image_ids):
            raise ValueError(f"{model} covers {len(by_image)} of {len(image_ids)} images")
        mentions = [class_mentions(by_image[image_id]) for image_id in image_ids]
        union = [detected[i] | named[i] for i in image_ids]
        recall = [len(m & agreed[i]) / len(agreed[i]) for m, i in zip(mentions, image_ids, strict=True) if agreed[i]]
        unsupported_rate = {i: (len(m - u) / len(m) if m else 0.0)
                            for m, u, i in zip(mentions, union, image_ids, strict=True)}
        entry = {"images": len(image_ids),
                 "captions_with_a_class": sum(bool(m) for m in mentions) / len(mentions),
                 "class_mentions_per_caption": statistics.fmean(len(m) for m in mentions),
                 "against_detector_and_references": rates(mentions, union),
                 "against_references_only": rates(mentions, [named[i] for i in image_ids]),
                 "against_detector_only": rates(mentions, [detected[i] for i in image_ids]),
                 "agreed_recall": statistics.fmean(recall) if recall else None,
                 "agreed_recall_images": len(recall),
                 "unsupported_examples": [
                     {"image_id": i, "classes": sorted(m - u)}
                     for m, u, i in zip(mentions, union, image_ids, strict=True) if m - u][:10]}
        for metric, per_image in gaps.get(model, {}).items():
            with_error = [per_image[i] for i in image_ids if unsupported_rate[i] > 0]
            without = [per_image[i] for i in image_ids if unsupported_rate[i] == 0]
            entry[f"{metric}_grounding_gap"] = {
                "with_unsupported": statistics.fmean(with_error) if with_error else None,
                "without_unsupported": statistics.fmean(without) if without else None,
                "difference_ci95": bootstrap_difference(with_error, without, args.bootstrap, args.seed),
                "images_with_unsupported": len(with_error),
                "spearman_rate_vs_gap": spearman([unsupported_rate[i] for i in image_ids],
                                                 [per_image[i] for i in image_ids])}
        results[model] = entry

    output = {"schema": "captionbench-hallucination-proxy/v1", "split": args.split, "images": len(image_ids),
              "detector": "torchvision fasterrcnn_resnet50_fpn_v2 COCO_V1, score >= 0.3, up to 16 boxes, "
                          "on the encoder view",
              "mapping": "captionbench.coco_words.class_mentions (own synonym list, CHAIR-style)",
              "status": "exploratory; detector and reference support are proxies, not human object labels",
              "prediction_files": [Path(path).name for path in paths],
              "reference_floor": floor, "models": results}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(output, indent=1) + "\n", encoding="utf-8")
    print("reference floor", {k: v for k, v in floor["against_detector_and_references"].items()})
    for model, entry in results.items():
        print(model, {key: round(value, 4) for key, value in entry["against_detector_and_references"].items()},
              "agreed recall", round(entry["agreed_recall"], 4) if entry["agreed_recall"] is not None else None)


if __name__ == "__main__":
    main()
