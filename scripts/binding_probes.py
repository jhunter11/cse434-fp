"""N4: blinded human binding labels for captions on development images.

Two subcommands.

``make`` writes one blinded form per rater and a private key:

* it samples ``--images`` confirmation images (validation split only);
* it takes one caption per image from each prediction file (one system per file);
* it gives every item a random ID, shuffles the items, and hides the system name.

Each rater labels four questions per caption with C (correct), W (wrong), or
N (the caption states nothing of this kind). ``docs/binding-probes.md`` defines
the questions.

``score`` reads the completed forms and the key. It reports, per question:

* agreement between the two raters (raw share and Cohen's kappa), computed
  before any adjudication;
* per system: the share of stated items that are correct, C / (C + W), with a
  95% bootstrap interval over images. With ``--adjudicated`` it uses the final
  labels. Without it, it uses only the items on which both raters agree;
* paired system differences, resampled over the same images.

Keep the forms, the key, and the images out of the public repository. The
``ratings/`` folder is in ``.gitignore``.

Examples:
    python scripts/binding_probes.py make --manifest data/flickr8k.jsonl \
        --image-ids configs/partition/confirm-ids.json --output-dir ratings/binding-01 \
        --predictions outputs/region-study/confirm-region-g-s17.jsonl \
            outputs/region-study/confirm-region-bc-s17.jsonl outputs/region-study/confirm-region-bg-s17.jsonl \
            outputs/study-improve/val-blip-large.jsonl
    python scripts/binding_probes.py score --key ratings/binding-01/private-key.json \
        --forms ratings/binding-01/form-a.csv ratings/binding-01/form-b.csv --output ratings/binding-01/scores.json
"""

import argparse
import csv
import json
import random
import secrets
import statistics
from pathlib import Path

from captionbench.data import load_manifest, read_jsonl

QUESTIONS = ("objects", "roles", "spatial", "attributes")
LABELS = ("C", "W", "N")
FIELDS = ("item_id", "image_id", "image_path", "caption", *QUESTIONS, "notes")


def cohen_kappa(first, second, categories=LABELS):
    """Cohen's kappa for two raters over the same items. None when chance agreement is 1."""
    if len(first) != len(second) or not first:
        raise ValueError("Kappa needs two label lists of the same nonzero length.")
    total = len(first)
    observed = sum(a == b for a, b in zip(first, second, strict=True)) / total
    expected = sum((first.count(c) / total) * (second.count(c) / total) for c in categories)
    return None if expected == 1 else (observed - expected) / (1 - expected)


def read_form(path, item_ids):
    with open(path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    labels = {}
    for row in rows:
        item = row.get("item_id", "")
        if item not in item_ids:
            raise ValueError(f"{path}: unknown item {item!r}")
        if item in labels:
            raise ValueError(f"{path}: duplicate item {item}")
        values = {}
        for question in QUESTIONS:
            value = (row.get(question) or "").strip().upper()
            if value not in LABELS:
                raise ValueError(f"{path}: item {item}, {question} must be C, W, or N (got {value!r})")
            values[question] = value
        labels[item] = values
    if set(labels) != set(item_ids):
        raise ValueError(f"{path}: {len(set(item_ids) - set(labels))} items have no labels")
    return labels


def make(args):
    output = Path(args.output_dir)
    key_path = output / "private-key.json"
    if key_path.exists():
        raise FileExistsError(f"{key_path} exists. Use a new --output-dir.")
    manifest = {row["image_id"]: row for row in load_manifest(args.manifest)}
    ids = sorted(json.loads(Path(args.image_ids).read_text(encoding="utf-8")))
    if any(manifest[i]["split"] != "val" for i in ids):
        raise ValueError("Binding probes use development (validation) images only. Test images stay sealed.")
    systems = {}
    for path in args.predictions:
        rows = [row for row in read_jsonl(path) if row["image_id"] in set(ids)]
        names = {row["model"] for row in rows}
        if len(names) != 1:
            raise ValueError(f"{path} must hold one system, found {sorted(names)}")
        systems[names.pop()] = {row["image_id"]: row["caption"] for row in rows}
    chosen = sorted(random.Random(args.seed).sample(ids, args.images))
    for name, captions in systems.items():
        missing = [i for i in chosen if i not in captions]
        if missing:
            raise ValueError(f"{name} has no caption for {len(missing)} chosen images")
    items, key = [], {}
    for image_id in chosen:
        for name, captions in systems.items():
            item_id = secrets.token_hex(4)
            while item_id in key:
                item_id = secrets.token_hex(4)
            key[item_id] = {"system": name, "image_id": image_id}
            items.append({"item_id": item_id, "image_id": image_id, "image_path": manifest[image_id]["image_path"],
                          "caption": captions[image_id]})
    random.Random(args.seed + 1).shuffle(items)
    output.mkdir(parents=True, exist_ok=True)
    for rater in args.raters:
        with open(output / f"form-{rater}.csv", "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            writer.writeheader()
            for item in items:
                writer.writerow({**item, **{question: "" for question in QUESTIONS}, "notes": ""})
    key_path.write_text(json.dumps({"seed": args.seed, "systems": sorted(systems), "images": chosen, "items": key},
                                   indent=1) + "\n", encoding="utf-8")
    print(f"{len(items)} items ({len(chosen)} images x {len(systems)} systems) for raters {args.raters} in {output}")


def accuracy(labels):
    stated = [value for value in labels if value != "N"]
    return sum(value == "C" for value in stated) / len(stated) if stated else None


def bootstrap_ratio(by_image, samples, seed):
    """Interval for C / (C + W), resampling images. by_image maps image -> list of labels."""
    images = sorted(by_image)
    generator = random.Random(seed)
    draws = []
    for _ in range(samples):
        picked = [label for image in generator.choices(images, k=len(images)) for label in by_image[image]]
        value = accuracy(picked)
        if value is not None:
            draws.append(value)
    if len(draws) < samples * 0.9:
        return None
    draws.sort()
    return [draws[int(0.025 * len(draws))], draws[int(0.975 * len(draws)) - 1]]


def score(args):
    key = json.loads(Path(args.key).read_text(encoding="utf-8"))
    items = key["items"]
    first, second = (read_form(path, items) for path in args.forms)
    agreement = {}
    for question in QUESTIONS:
        a = [first[item][question] for item in sorted(items)]
        b = [second[item][question] for item in sorted(items)]
        agreement[question] = {"raw": sum(x == y for x, y in zip(a, b, strict=True)) / len(a),
                               "cohen_kappa": cohen_kappa(a, b), "items": len(a)}
    if args.adjudicated:
        final = read_form(args.adjudicated, items)
        source = "adjudicated labels"
    else:
        final = {item: {q: first[item][q] if first[item][q] == second[item][q] else None for q in QUESTIONS}
                 for item in items}
        source = "items where both raters agree (no adjudication yet)"
    systems = {}
    for question in QUESTIONS:
        for name in key["systems"]:
            by_image = {}
            for item, meta in items.items():
                if meta["system"] == name and final[item][question] is not None:
                    by_image.setdefault(meta["image_id"], []).append(final[item][question])
            flat = [label for labels in by_image.values() for label in labels]
            systems.setdefault(name, {})[question] = {
                "correct_share_of_stated": accuracy(flat), "stated": sum(v != "N" for v in flat), "items": len(flat),
                "ci95": bootstrap_ratio(by_image, args.bootstrap, args.seed)}
    contrasts = {}
    for index, first_name in enumerate(key["systems"]):
        for second_name in key["systems"][index + 1:]:
            for question in QUESTIONS:
                pairs = {}
                for item, meta in items.items():
                    if meta["system"] in (first_name, second_name) and final[item][question] is not None:
                        pairs.setdefault(meta["image_id"], {}).setdefault(meta["system"], []).append(
                            final[item][question])
                images = sorted(pairs)
                generator = random.Random(args.seed)
                draws = []
                for _ in range(args.bootstrap):
                    picked = generator.choices(images, k=len(images))
                    a = accuracy([v for image in picked for v in pairs[image].get(first_name, [])])
                    b = accuracy([v for image in picked for v in pairs[image].get(second_name, [])])
                    if a is not None and b is not None:
                        draws.append(a - b)
                a = accuracy([v for image in images for v in pairs[image].get(first_name, [])])
                b = accuracy([v for image in images for v in pairs[image].get(second_name, [])])
                draws.sort()
                contrasts.setdefault(f"{first_name} - {second_name}", {})[question] = {
                    "difference": a - b if a is not None and b is not None else None,
                    "ci95": ([draws[int(0.025 * len(draws))], draws[int(0.975 * len(draws)) - 1]]
                             if len(draws) >= args.bootstrap * 0.9 else None)}
    result = {"schema": "captionbench-binding-probes/v1", "status": "exploratory (development images)",
              "images": len(key["images"]), "systems": key["systems"], "label_source": source,
              "agreement_before_adjudication": agreement, "per_system": systems, "contrasts": contrasts,
              "mean_kappa": statistics.fmean(v["cohen_kappa"] for v in agreement.values()
                                             if v["cohen_kappa"] is not None)}
    Path(args.output).write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"agreement": agreement, "label_source": source}, indent=1))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    maker = commands.add_parser("make", help="Write blinded forms and a private key")
    maker.add_argument("--manifest", required=True)
    maker.add_argument("--image-ids", required=True)
    maker.add_argument("--predictions", nargs="+", required=True, help="One caption file per system")
    maker.add_argument("--images", type=int, default=40)
    maker.add_argument("--raters", nargs="+", default=["a", "b"])
    maker.add_argument("--seed", type=int, default=20261130)
    maker.add_argument("--output-dir", required=True)
    scorer = commands.add_parser("score", help="Agreement and per-system binding accuracy")
    scorer.add_argument("--key", required=True)
    scorer.add_argument("--forms", nargs=2, required=True, help="The two completed rater forms")
    scorer.add_argument("--adjudicated", help="Optional final form after adjudication")
    scorer.add_argument("--bootstrap", type=int, default=2000)
    scorer.add_argument("--seed", type=int, default=20261130)
    scorer.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    make(args) if args.command == "make" else score(args)


if __name__ == "__main__":
    main()
