"""Data, cache, training, and prediction helpers for the region (box) decoders.

The training loop follows ``experiment.fit_condition`` step for step: AdamW,
gradient clipping, one shuffled pass over every training caption per epoch, and
the epoch with the lowest validation next-token loss kept. With the per-box
classification head on, the training loss adds ``box_loss_weight`` times the
mean box cross-entropy. Epoch selection still uses the caption loss alone, so
every arm uses the same selection rule.
"""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import json
import time

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torch.nn.utils.rnn import pad_sequence

from .experiment import _json_write, _sha256, dataset_signature, seed_everything, validate_records, Vocabulary
from .models import ModelConfig
from .regions import RegionCaptioner, RegionOptions, WHOLE_VIEW_INDEX, grid_cell_boxes, pack_regions

IGNORE_LABEL = -100
CROP_RESIZE, CROP_SIZE = 256, 224


def resized_size(width, height, size=CROP_RESIZE):
    """Output (width, height) of torchvision ``Resize(size)`` for one int size (shorter side)."""
    if width <= height:
        return size, int(size * height / width)
    return int(size * width / height), size


def encoder_view(width, height, resize=CROP_RESIZE, crop=CROP_SIZE):
    """The region of the original image that ``Resize(resize)`` then ``CenterCrop(crop)`` keeps.

    Returns (left, top, right, bottom) in original pixel-edge coordinates, as floats.
    Resize scales pixel-edge coordinates linearly. CenterCrop's offsets follow
    torchvision: int(round((size - crop) / 2)).
    """
    new_width, new_height = resized_size(width, height, resize)
    if new_width < crop or new_height < crop:
        raise ValueError("The resized image is smaller than the crop.")
    left = int(round((new_width - crop) / 2.0))
    top = int(round((new_height - crop) / 2.0))
    scale_x, scale_y = width / new_width, height / new_height
    return left * scale_x, top * scale_y, (left + crop) * scale_x, (top + crop) * scale_y


# ---------------------------------------------------------------- cache

def save_region_cache(path, regions, records, source):
    """Write a new region cache with a provenance sidecar. Refuses to overwrite."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"Cache already exists: {path}")
    expected = {record["image_id"] for record in records}
    if set(regions) != expected:
        raise ValueError("The region cache must cover exactly the given image IDs.")
    for image_id, item in regions.items():
        packed, labels = item["packed"], item["labels"]
        if packed.ndim != 2 or labels.shape != (packed.shape[0],) or not torch.isfinite(packed).all():
            raise ValueError(f"Invalid packed regions for {image_id}")
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {"dataset_signature": dataset_signature(records), "images": len(records),
                "image_ids": sorted(expected), "source": source}
    temporary = path.with_name(path.name + ".tmp")
    torch.save({"regions": regions, "metadata": metadata}, temporary)
    temporary.replace(path)
    metadata["cache_file_sha256"] = _sha256(path)
    _json_write(path.with_suffix(path.suffix + ".json"), metadata)
    return metadata


def load_region_cache(path, records):
    """Load a region cache after checking its file hash and the dataset signature.

    ``records`` must be exactly the image records that the cache was built from:
    same IDs, splits, image hashes, and reference captions.
    """
    path = Path(path)
    sidecar = path.with_suffix(path.suffix + ".json")
    if not sidecar.is_file():
        raise ValueError("Region cache is missing its provenance sidecar.")
    saved = json.loads(sidecar.read_text(encoding="utf-8"))
    digest = _sha256(path)
    if saved.get("cache_file_sha256") != digest:
        raise ValueError("Region cache bytes do not match the sidecar hash.")
    cache = torch.load(path, map_location="cpu", weights_only=True)
    metadata = cache["metadata"]
    if metadata["dataset_signature"] != dataset_signature(records):
        raise ValueError("Region cache dataset signature does not match the current records")
    if set(cache["regions"]) != {record["image_id"] for record in records}:
        raise ValueError("Region cache image IDs do not match the current records")
    return cache["regions"], {**metadata, "cache_file_sha256": digest}


def cell_regions(grids, regions, include_boxes, cells_per_side=None):
    """Turn grid cells into regions, for the GR, GB, GR4 and GR16 control arms.

    Each image gets the whole-view region (region 0 of the region cache), then its
    detected object regions and their padding if ``include_boxes``, then one region
    per grid cell with the cell's box. Grid cells and box regions are both means of
    DINOv2 patch tokens, so they share one feature space. Every label is ignored.

    ``cells_per_side`` makes coarser tiles: the mean of equal square blocks of the
    8 x 8 grid (2 gives 4 tiles, 4 gives 16). The grid side must divide evenly.
    """
    result = {}
    for image_id, item in regions.items():
        packed = item["packed"]
        grid = grids[image_id]
        if cells_per_side is not None and cells_per_side != grid.shape[1]:
            if grid.shape[1] % cells_per_side or grid.shape[2] % cells_per_side:
                raise ValueError(f"A {grid.shape[1]} x {grid.shape[2]} grid does not split into "
                                 f"{cells_per_side} x {cells_per_side} equal tiles.")
            kernel = (grid.shape[1] // cells_per_side, grid.shape[2] // cells_per_side)
            grid = torch.nn.functional.avg_pool2d(grid[None], kernel)[0]
        channels, height, width = grid.shape
        if packed.shape[1] != channels + 5:
            raise ValueError("The grid and region caches have different feature sizes.")
        cells = pack_regions(grid.flatten(1).T[None], grid_cell_boxes(height, width)[None],
                             torch.ones(1, height * width, dtype=torch.bool))[0]
        parts = [packed[:1], packed[1:], cells] if include_boxes else [packed[:1], cells]
        merged = torch.cat(parts).contiguous()
        result[image_id] = {"packed": merged,
                            "labels": torch.full((merged.shape[0],), IGNORE_LABEL, dtype=torch.long)}
    return result


QUADRANT_BOXES = ((0.0, 0.0, 0.5, 0.5), (0.5, 0.0, 1.0, 0.5), (0.0, 0.5, 0.5, 1.0), (0.5, 0.5, 1.0, 1.0))


def object_cell_mask(boxes, height, width, interaction=True):
    """Cells whose centers lie inside any box, plus the box that joins the first two boxes.

    ``boxes`` are [x1, y1, x2, y2] fractions in detector score order. A box too small
    to hold a cell center takes the cell under its center (``covered_cells``).
    """
    from .probes import covered_cells

    mask = torch.zeros(height, width, dtype=torch.bool)
    boxes = [list(map(float, box)) for box in boxes]
    if interaction and len(boxes) >= 2:
        first, second = boxes[0], boxes[1]
        boxes = boxes + [[min(first[0], second[0]), min(first[1], second[1]),
                          max(first[2], second[2]), max(first[3], second[3])]]
    for box in boxes:
        top, bottom, left, right = covered_cells(box, height, width)
        mask[top:bottom, left:right] = True
    return mask


def object_cell_regions(grids, regions, interaction=True):
    """Detector-guided tokens for the hybrid arm OC.

    Each image gets the whole-view region (region 0 of the region cache), then the
    grid cells under its detected boxes (and under the box that joins the two top
    boxes), each with its cell box, then one background region per image quarter:
    the mean of the cells that are left, with the quarter as its box. The detector
    chooses where the fine cells go. The box features themselves are not used.
    Every image is padded to 1 + cells + 4 regions. Every label is ignored.
    """
    result = {}
    for image_id, item in regions.items():
        packed = item["packed"]
        grid = grids[image_id]
        channels, height, width = grid.shape
        if packed.shape[1] != channels + 5:
            raise ValueError("The grid and region caches have different feature sizes.")
        valid = packed[:, channels + 4] > 0.5
        boxes = packed[1:][valid[1:], channels:channels + 4].tolist()
        mask = object_cell_mask(boxes, height, width, interaction=interaction)
        cells = grid.flatten(1).T
        features = [cells[mask.flatten()]]
        cell_boxes = [grid_cell_boxes(height, width)[mask.flatten()]]
        for quarter, (rows, columns) in enumerate(((slice(0, height // 2), slice(0, width // 2)),
                                                   (slice(0, height // 2), slice(width // 2, width)),
                                                   (slice(height // 2, height), slice(0, width // 2)),
                                                   (slice(height // 2, height), slice(width // 2, width)))):
            left = ~mask[rows, columns]
            if left.any():
                features.append(grid[:, rows, columns][:, left].mean(dim=1)[None])
                cell_boxes.append(torch.tensor([QUADRANT_BOXES[quarter]], dtype=grid.dtype))
        features, cell_boxes = torch.cat(features), torch.cat(cell_boxes)
        size = height * width + 4
        count = features.shape[0]
        padded_features = torch.zeros(size, channels, dtype=grid.dtype)
        padded_boxes = torch.tensor([[0.0, 0.0, 1.0, 1.0]], dtype=grid.dtype).repeat(size, 1)
        padded_features[:count], padded_boxes[:count] = features, cell_boxes
        valid_rows = torch.arange(size) < count
        tokens = pack_regions(padded_features[None], padded_boxes[None], valid_rows[None])[0]
        merged = torch.cat([packed[:1], tokens]).contiguous()
        result[image_id] = {"packed": merged,
                            "labels": torch.full((merged.shape[0],), IGNORE_LABEL, dtype=torch.long)}
    return result


# ---------------------------------------------------------------- data

class RegionCaptionDataset(Dataset):
    """One item per reference caption: packed regions, caption IDs, per-box labels, image ID."""

    def __init__(self, regions, records, vocab, max_length=30):
        self.regions, self.vocab, self.max_length = regions, vocab, max_length
        self.items = [(record["image_id"], caption) for record in records for caption in record["references"]]
        for image_id, _ in self.items:
            if image_id not in regions:
                raise KeyError(f"Missing cached regions for {image_id}")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        image_id, caption = self.items[index]
        item = self.regions[image_id]
        tokens = torch.tensor(self.vocab.encode(caption, self.max_length), dtype=torch.long)
        return item["packed"], tokens, item["labels"], image_id


def collate_regions(batch):
    packed, tokens, labels, ids = zip(*batch)
    # Every cached image has the same region count (padded), so stacking is exact.
    return torch.stack(packed), pad_sequence(tokens, batch_first=True, padding_value=0), torch.stack(labels), list(ids)


def make_region_loader(regions, records, vocab, max_length=30, batch_size=32, shuffle=False, seed=17):
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(RegionCaptionDataset(regions, records, vocab, max_length), batch_size=batch_size,
                      shuffle=shuffle, collate_fn=collate_regions, generator=generator, num_workers=0)


def _region_epoch(model, loader, device, pad_id, box_loss_weight, optimizer=None, gradient_clip=1.0):
    training = optimizer is not None
    model.train(training)
    caption_sum, caption_tokens = 0.0, 0
    box_sum, box_correct, box_count = 0.0, 0, 0
    caption_criterion = nn.CrossEntropyLoss(ignore_index=pad_id, reduction="sum")
    box_criterion = nn.CrossEntropyLoss(ignore_index=IGNORE_LABEL, reduction="sum")
    classify = model.options.classify
    with torch.set_grad_enabled(training):
        for packed, tokens, labels, _ in loader:
            packed, tokens, labels = packed.to(device), tokens.to(device), labels.to(device)
            logits, regions = model(packed, tokens[:, :-1], return_regions=True)
            targets = tokens[:, 1:]
            token_count = int(targets.ne(pad_id).sum())
            caption_loss_sum = caption_criterion(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
            loss = caption_loss_sum / max(token_count, 1)
            if classify:
                box_logits = model.classify_boxes(regions)
                labeled = int(labels.ne(IGNORE_LABEL).sum())
                box_loss_sum = box_criterion(box_logits.reshape(-1, box_logits.size(-1)), labels.reshape(-1))
                if labeled:
                    loss = loss + box_loss_weight * box_loss_sum / labeled
                    keep = labels.ne(IGNORE_LABEL)
                    box_correct += int((box_logits.argmax(-1)[keep] == labels[keep]).sum())
                box_sum += float(box_loss_sum.detach())
                box_count += labeled
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss")
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
                optimizer.step()
            caption_sum += float(caption_loss_sum.detach())
            caption_tokens += token_count
    if caption_tokens == 0:
        raise ValueError("No target tokens in epoch")
    result = {"token_loss": caption_sum / caption_tokens}
    if classify and box_count:
        result.update(box_loss=box_sum / box_count, box_accuracy=box_correct / box_count, boxes=box_count)
    return result


def fit_region_condition(regions, train_records, val_records, vocab, run_dir, model_config, options, seed=17,
                         epochs=12, batch_size=32, learning_rate=3e-4, weight_decay=0.01, gradient_clip=1.0,
                         max_length=30, box_loss_weight=0.5, device="cpu"):
    """Fit one region run and reload its lowest validation caption-loss checkpoint."""
    if epochs < 1 or batch_size < 1 or learning_rate <= 0 or gradient_clip <= 0 or box_loss_weight < 0:
        raise ValueError("Training limits must be positive")
    train_records, val_records = list(train_records), list(val_records)
    if any(record["split"] != "train" for record in train_records) or any(record["split"] != "val" for record in val_records):
        raise ValueError("Region training accepts training and validation records only; keep test held out")
    validate_records([*train_records, *val_records], verify_files=False)
    if not 2 <= max_length <= model_config.max_length:
        raise ValueError("Caption max_length must fit model positional capacity")
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=False)
    seed_everything(seed)
    model = RegionCaptioner(len(vocab), vocab.pad_id, model_config, options).to(device)
    train_loader = make_region_loader(regions, train_records, vocab, max_length, batch_size, True, seed)
    val_loader = make_region_loader(regions, val_records, vocab, max_length, batch_size, False, seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    active = set(model.active_parameter_names())
    metadata = {"model": "RegionCaptioner", "options": asdict(options), "seed": seed,
                "model_config": asdict(model_config), "vocabulary": vocab.to_dict(),
                "dataset_signature": dataset_signature([*train_records, *val_records]),
                "train_image_ids": sorted(record["image_id"] for record in train_records),
                "validation_image_ids": sorted(record["image_id"] for record in val_records),
                "epochs_requested": epochs, "batch_size": batch_size, "learning_rate": learning_rate,
                "weight_decay": weight_decay, "gradient_clip": gradient_clip, "max_length": max_length,
                "box_loss_weight": box_loss_weight if options.classify else 0.0,
                "selection_metric": "minimum validation next-token cross entropy (caption loss only)",
                "torch_version": str(torch.__version__), "device": str(device),
                "deterministic_algorithms": "enabled with warn_only=True",
                "allocated_parameters": sum(p.numel() for p in model.parameters()),
                "trainable_parameters": sum(p.numel() for n, p in model.named_parameters() if n in active)}
    _json_write(run_dir / "metadata.json", metadata)
    history, best_loss, best_epoch = [], float("inf"), None
    try:
        for epoch in range(1, epochs + 1):
            started = time.perf_counter()
            train = _region_epoch(model, train_loader, device, vocab.pad_id, box_loss_weight, optimizer, gradient_clip)
            validation = _region_epoch(model, val_loader, device, vocab.pad_id, box_loss_weight)
            row = {"epoch": epoch, "train_token_loss": train["token_loss"],
                   "validation_token_loss": validation["token_loss"],
                   "elapsed_seconds": time.perf_counter() - started}
            for key in ("box_loss", "box_accuracy"):
                if key in validation:
                    row[f"train_{key}"], row[f"validation_{key}"] = train[key], validation[key]
            history.append(row)
            if validation["token_loss"] < best_loss:
                best_loss, best_epoch = validation["token_loss"], epoch
                checkpoint = {"state_dict": {name: value.detach().cpu().clone() for name, value in model.state_dict().items()},
                              "metadata": metadata, "best_epoch": best_epoch, "best_validation_loss": best_loss}
                temporary = run_dir / "best.pt.tmp"
                torch.save(checkpoint, temporary)
                temporary.replace(run_dir / "best.pt")
            _json_write(run_dir / "history.json", {"epochs": history, "best_epoch": best_epoch,
                                                   "best_validation_loss": best_loss, "status": "running"})
    except Exception as exc:
        _json_write(run_dir / "history.json", {"epochs": history, "best_epoch": best_epoch,
                    "best_validation_loss": best_loss if best_epoch else None, "status": "failed", "error": repr(exc)})
        raise
    model, _, _ = load_region_run(run_dir, device)
    result = {"metadata": metadata, "epochs": history, "best_epoch": best_epoch,
              "best_validation_loss": best_loss, "status": "complete", "run_dir": str(run_dir.resolve())}
    _json_write(run_dir / "history.json", result)
    return model, result


def load_region_run(run_dir, device="cpu"):
    checkpoint = torch.load(Path(run_dir) / "best.pt", map_location="cpu", weights_only=True)
    metadata = checkpoint["metadata"]
    model = RegionCaptioner(len(metadata["vocabulary"]["words"]), 0, ModelConfig(**metadata["model_config"]),
                            RegionOptions(**metadata["options"]))
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval(), Vocabulary.from_dict(metadata["vocabulary"]), checkpoint


def predict_region_records(model, regions, records, vocab, device="cpu", batch_size=32, max_new_tokens=24,
                           num_beams=1):
    """Caption each image from its regions only. ``num_beams=1`` is greedy decoding."""
    model.to(device).eval()
    predictions = {}
    with torch.inference_mode():
        for start in range(0, len(records), batch_size):
            ids = [record["image_id"] for record in records[start:start + batch_size]]
            packed = torch.stack([regions[image_id]["packed"] for image_id in ids]).to(device)
            if num_beams == 1:
                generated = model.generate(packed, vocab.bos_id, vocab.eos_id, max_new_tokens=max_new_tokens)
            else:
                generated = model.generate_beam(packed, vocab.bos_id, vocab.eos_id, num_beams=num_beams,
                                                max_new_tokens=max_new_tokens)
            for image_id, tokens in zip(ids, generated.cpu().tolist()):
                predictions[image_id] = vocab.decode(tokens)
    return predictions


def box_classification_report(model, regions, records, class_names, device="cpu", batch_size=64):
    """Agreement of the per-box head with the detector's class on held-out images.

    The detector label is a pseudo-label, not a human annotation. The majority
    baseline always predicts the most frequent detector class on these images.
    """
    if not model.options.classify:
        raise ValueError("This run has no per-box classification head.")
    model.to(device).eval()
    correct = total = 0
    counts, hits = {}, {}
    rows = []
    with torch.inference_mode():
        for start in range(0, len(records), batch_size):
            ids = [record["image_id"] for record in records[start:start + batch_size]]
            packed = torch.stack([regions[image_id]["packed"] for image_id in ids]).to(device)
            labels = torch.stack([regions[image_id]["labels"] for image_id in ids]).to(device)
            encoded, _, _ = model.encode(packed)
            predicted = model.classify_boxes(encoded).argmax(-1)
            for row_index, image_id in enumerate(ids):
                for box_index in range(labels.shape[1]):
                    target = int(labels[row_index, box_index])
                    if target == IGNORE_LABEL:
                        continue
                    guess = int(predicted[row_index, box_index])
                    counts[target] = counts.get(target, 0) + 1
                    hits[target] = hits.get(target, 0) + int(guess == target)
                    correct += int(guess == target)
                    total += 1
                    rows.append({"image_id": image_id, "box": box_index, "detector": class_names[target],
                                 "predicted": class_names[guess]})
    majority = max(counts, key=counts.get) if counts else None
    return {"boxes": total, "accuracy": correct / total if total else None,
            "majority_class": class_names[majority] if majority is not None else None,
            "majority_baseline_accuracy": counts[majority] / total if total else None,
            "per_class": {class_names[label]: {"boxes": counts[label], "accuracy": hits[label] / counts[label]}
                          for label in sorted(counts, key=counts.get, reverse=True)},
            "label_source": "detector class (pseudo-label), not a human annotation",
            "rows": rows}


__all__ = ["encoder_view", "resized_size", "save_region_cache", "load_region_cache", "cell_regions",
           "object_cell_mask", "object_cell_regions", "fit_region_condition",
           "load_region_run", "predict_region_records", "box_classification_report", "IGNORE_LABEL",
           "WHOLE_VIEW_INDEX"]
