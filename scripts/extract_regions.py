"""Detect object boxes and cache frozen DINOv2 grid and box features for the region study.

For every training and validation image the script:

1. takes the 224-pixel view that the frozen encoder sees: Resize(256) and
   CenterCrop(224), the same ImageNet transform as ``train_decoder.py``;
2. runs DINOv2-base on that view and keeps its 16 x 16 patch grid;
3. runs a COCO-pretrained Faster R-CNN (torchvision ResNet-50 FPN v2) on the
   same region of the original full-resolution image, so the boxes cover what
   the encoder sees;
4. keeps up to ``--max-boxes`` boxes with score >= ``--score-threshold``, in
   score order, as fractions of the view;
5. pools one feature per box with RoIAlign over the 16 x 16 patch grid
   (2 x 2 bins, averaged), plus one whole-view region first;
6. average-pools the 16 x 16 grid to 8 x 8, which is the grid the existing
   DINOv2 decoder (``DinoGrid``) uses.

It writes two caches, each with a provenance sidecar (file hash, dataset
signature, encoder and detector state hashes, settings):

* ``grid-dinov2.pt``: one [768, 8, 8] grid per image, for the grid arms;
* ``regions-dinov2-frcnn.pt``: packed regions and per-box detector labels.

The test split stays sealed. The default run (``--split trainval``) refuses test
images. ``--split test`` exists only for the one sealed test run in
``docs/sealed-test.md``. It needs ``--reference-cache``, and it stops unless the
encoder and the detector have the same state hashes as that study cache.

Example:
    python scripts/extract_regions.py --manifest data/flickr8k.jsonl --output-dir outputs/region-study/cache
    python scripts/extract_regions.py --manifest data/flickr8k.jsonl --split test \
        --reference-cache outputs/region-study/cache --output-dir outputs/sealed-test/cache
"""

import argparse
import hashlib
import importlib.util
import json
import math
import time
from importlib.metadata import version
from pathlib import Path

import torch
from torch import nn

from captionbench.custom.experiment import _sha256, save_feature_cache
from captionbench.custom.region_data import IGNORE_LABEL, encoder_view, save_region_cache
from captionbench.custom.regions import pack_regions
from captionbench.data import load_manifest

ROOT = Path(__file__).resolve().parents[1]


def _train_decoder_module():
    spec = importlib.util.spec_from_file_location("train_decoder", ROOT / "scripts" / "train_decoder.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def state_digest(module):
    digest = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        tensor = value.detach().cpu().contiguous()
        digest.update(f"{name}:{tensor.dtype}:{tuple(tensor.shape)}".encode())
        digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--score-threshold", type=float, default=0.3)
    parser.add_argument("--max-boxes", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=4,
                        help="Images per step. 16 overflowed 12 GB of GPU memory and ran 14 times slower")
    parser.add_argument("--limit", type=int, help="Smoke runs only: first N train and first N val images")
    parser.add_argument("--split", choices=["trainval", "test"], default="trainval",
                        help="trainval: the study cache. test: the one sealed test run (docs/sealed-test.md)")
    parser.add_argument("--reference-cache", help="Study cache folder. The encoder and detector state hashes "
                        "must equal its sidecars. Required with --split test")
    args = parser.parse_args(argv)
    if args.split == "test" and (not args.reference_cache or args.limit):
        raise ValueError("--split test needs --reference-cache and takes no --limit")

    from PIL import Image
    from torchvision import models
    from torchvision.models.detection import FasterRCNN_ResNet50_FPN_V2_Weights, fasterrcnn_resnet50_fpn_v2
    from torchvision.ops import roi_align
    from torchvision.transforms.functional import to_tensor

    output = Path(args.output_dir)
    grid_path, region_path = output / "grid-dinov2.pt", output / "regions-dinov2-frcnn.pt"
    for path in (grid_path, region_path):
        if path.exists():
            raise FileExistsError(f"{path} exists. Use a new --output-dir for a new cache.")
    rows = load_manifest(args.manifest)
    splits = ("train", "val") if args.split == "trainval" else ("test",)
    records = [{**row, "sha256": row["image_sha256"]} for row in rows if row["split"] in splits]
    if args.split == "trainval" and any(row["split"] == "test" for row in records):
        raise ValueError("Test images stay sealed")
    if args.limit:
        records = ([row for row in records if row["split"] == "train"][:args.limit]
                   + [row for row in records if row["split"] == "val"][:args.limit])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    started = time.perf_counter()

    decoder_script = _train_decoder_module()
    encoder = decoder_script.DinoGrid().backbone.to(device).eval().requires_grad_(False)
    transform = models.ResNet50_Weights.IMAGENET1K_V1.transforms()
    weights = FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1
    detector = fasterrcnn_resnet50_fpn_v2(weights=weights, box_score_thresh=args.score_threshold)
    detector = detector.to(device).eval().requires_grad_(False)
    categories = weights.meta["categories"]
    real_ids = [index for index, name in enumerate(categories) if name not in ("__background__", "N/A")]
    contiguous = {category: index for index, category in enumerate(real_ids)}
    class_names = [categories[index] for index in real_ids]
    region_count = args.max_boxes + 1
    encoder_hash, detector_hash = state_digest(encoder), state_digest(detector)
    if args.reference_cache:
        reference = Path(args.reference_cache)
        grid_ref = json.loads((reference / "grid-dinov2.pt.json").read_text(encoding="utf-8"))["feature_source"]
        region_ref = json.loads((reference / "regions-dinov2-frcnn.pt.json").read_text(encoding="utf-8"))["source"]
        expected = {"encoder": (grid_ref["encoder"], f"{decoder_script.DINOV2_ID}@{decoder_script.DINOV2_REVISION}"),
                    "encoder_state_sha256": (grid_ref["encoder_state_sha256"], encoder_hash),
                    "detector_state_sha256": (region_ref["detector_state_sha256"], detector_hash),
                    "score_threshold": (region_ref["score_threshold"], args.score_threshold),
                    "max_boxes": (region_ref["max_boxes"], args.max_boxes),
                    "transform": (grid_ref["transform"], repr(transform))}
        changed = {key: pair for key, pair in expected.items() if pair[0] != pair[1]}
        if changed:
            raise ValueError(f"Extractor differs from the reference cache: {changed}")
        print(f"Encoder and detector match {reference}", flush=True)

    grids, regions, detections = {}, {}, {}
    box_counts = []
    with torch.inference_mode():
        for start in range(0, len(records), args.batch_size):
            batch = records[start:start + args.batch_size]
            views, crops, geometry = [], [], []
            for record in batch:
                path = Path(record["image_path"])
                if _sha256(path) != record["sha256"]:
                    raise ValueError(f"Image bytes changed for {record['image_id']}")
                with Image.open(path) as image:
                    image = image.convert("RGB")
                    width, height = image.size
                    left, top, right, bottom = encoder_view(width, height)
                    # Integer crop that contains the float view; boxes are mapped back exactly below.
                    box = (max(0, math.floor(left)), max(0, math.floor(top)), min(width, math.ceil(right)),
                           min(height, math.ceil(bottom)))
                    views.append(transform(image))
                    crops.append(to_tensor(image.crop(box)))
                    geometry.append((left, top, right, bottom, box))
            patches = encoder(pixel_values=torch.stack(views).to(device)).last_hidden_state[:, 1:]
            side = int(patches.shape[1] ** 0.5)
            if side * side != patches.shape[1]:
                raise ValueError("DINOv2 did not return a square patch grid")
            grid16 = patches.transpose(1, 2).reshape(patches.shape[0], -1, side, side).float()
            grid8 = nn.functional.avg_pool2d(grid16, 2)
            outputs = detector([crop.to(device) for crop in crops])
            for index, record in enumerate(batch):
                left, top, right, bottom, (crop_left, crop_top, _, _) = geometry[index]
                found = outputs[index]
                order = found["scores"].argsort(descending=True)
                pixel_boxes = found["boxes"][order].float()
                labels = found["labels"][order]
                scores = found["scores"][order]
                # Crop pixels -> original pixels -> fractions of the encoder view.
                view_w, view_h = right - left, bottom - top
                fractions = torch.stack((
                    (pixel_boxes[:, 0] + crop_left - left) / view_w, (pixel_boxes[:, 1] + crop_top - top) / view_h,
                    (pixel_boxes[:, 2] + crop_left - left) / view_w, (pixel_boxes[:, 3] + crop_top - top) / view_h,
                ), dim=-1).clamp(0.0, 1.0)
                keep = ((fractions[:, 2] - fractions[:, 0]) >= 1 / 224) & ((fractions[:, 3] - fractions[:, 1]) >= 1 / 224)
                fractions, labels, scores = fractions[keep][:args.max_boxes], labels[keep][:args.max_boxes], scores[keep][:args.max_boxes]
                count = fractions.shape[0]
                box_counts.append(count)
                all_boxes = torch.cat((torch.tensor([[0.0, 0.0, 1.0, 1.0]], device=device), fractions))
                rois = torch.cat((torch.zeros(count + 1, 1, device=device), all_boxes * side), dim=1)
                pooled = roi_align(grid16[index:index + 1], rois, output_size=(2, 2), spatial_scale=1.0,
                                   sampling_ratio=2, aligned=True).mean(dim=(2, 3))
                features = torch.zeros(region_count, pooled.shape[1])
                boxes = torch.tensor([[0.0, 0.0, 1.0, 1.0]]).repeat(region_count, 1)  # padding keeps a valid shape
                valid = torch.zeros(region_count, dtype=torch.bool)
                features[:count + 1] = pooled.cpu()
                boxes[:count + 1] = all_boxes.cpu()
                valid[:count + 1] = True
                box_labels = torch.full((region_count,), IGNORE_LABEL, dtype=torch.long)
                box_labels[1:count + 1] = torch.tensor([contiguous[int(label)] for label in labels.cpu()],
                                                       dtype=torch.long)
                packed = pack_regions(features[None], boxes[None], valid[None])[0]
                regions[record["image_id"]] = {"packed": packed.contiguous(), "labels": box_labels}
                grids[record["image_id"]] = grid8[index].cpu().contiguous()
                detections[record["image_id"]] = {
                    "boxes": [[round(float(v), 5) for v in row] for row in fractions.cpu()],
                    "labels": [class_names[contiguous[int(label)]] for label in labels.cpu()],
                    "scores": [round(float(v), 4) for v in scores.cpu()]}
            if (start // args.batch_size) % 50 == 0:
                print(f"{start + len(batch)}/{len(records)} images, {time.perf_counter() - started:.0f}s", flush=True)

    environment = {"torch": version("torch"), "torchvision": version("torchvision"),
                   "transformers": version("transformers"),
                   "device": torch.cuda.get_device_name(0) if device == "cuda" else "CPU"}
    encoder_source = {"encoder": f"{decoder_script.DINOV2_ID}@{decoder_script.DINOV2_REVISION}",
                      "encoder_state_sha256": encoder_hash, "transform": repr(transform),
                      "patch_grid": [side, side], **environment}
    grid_source = {**encoder_source, "grid": "16 x 16 patch tokens, class token dropped, avg_pool2d(2) to 8 x 8",
                   "matches": "train_decoder.DinoGrid"}
    region_source = {**encoder_source,
                     "detector": f"torchvision fasterrcnn_resnet50_fpn_v2 {weights.url}",
                     "detector_state_sha256": detector_hash,
                     "detector_input": "original-resolution crop of the encoder view (Resize 256, CenterCrop 224)",
                     "score_threshold": args.score_threshold, "max_boxes": args.max_boxes,
                     "min_box_side": "1/224 of the view after clipping",
                     "box_feature": "roi_align on the 16 x 16 patch grid, output 2 x 2, sampling_ratio 2, "
                                    "aligned=True, mean over the 4 bins",
                     "region_0": "whole view [0, 0, 1, 1]", "packing": "feature (768), x1, y1, x2, y2, valid",
                     "class_names": class_names, "label_padding": IGNORE_LABEL}
    output.mkdir(parents=True, exist_ok=True)
    grid_meta = save_feature_cache(grid_path, grids, records, grid_source)
    region_meta = save_region_cache(region_path, regions, records, region_source)
    (output / "detections.json").write_text(json.dumps(detections) + "\n", encoding="utf-8")
    counts = torch.tensor(box_counts, dtype=torch.float32)
    label_counts = {}
    for item in detections.values():
        for name in item["labels"]:
            label_counts[name] = label_counts.get(name, 0) + 1
    summary = {"images": len(records), "seconds": round(time.perf_counter() - started, 1),
               "boxes_per_image": {"mean": float(counts.mean()), "median": float(counts.median()),
                                   "zero_box_images": int((counts == 0).sum()),
                                   "at_cap": int((counts == args.max_boxes).sum())},
               "top_classes": dict(sorted(label_counts.items(), key=lambda kv: -kv[1])[:20]),
               "grid_cache_sha256": grid_meta["cache_file_sha256"],
               "region_cache_sha256": region_meta["cache_file_sha256"]}
    (output / "extraction-summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
