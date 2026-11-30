"""Offline checks for the region (box) decoders. They do not measure caption quality."""
import math
import tempfile
import unittest
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from captionbench.custom.experiment import build_vocab
from captionbench.custom.models import Captioner, ModelConfig, spatial_coordinates
from captionbench.custom.region_data import (IGNORE_LABEL, encoder_view, fit_region_condition, load_region_cache,
                                             load_region_run, predict_region_records, resized_size,
                                             save_region_cache)
from captionbench.custom.regions import (RegionCaptioner, RegionOptions, box_relation_geometry, grid_cell_boxes,
                                         pack_regions, sinusoid_geometry_embedding)


def ort_reference_embedding(boxes, dim_g=64, wave_len=1000.0):
    """A line-by-line port of BoxRelationalEmbedding from the ORT release, for one batch.

    The release uses pixel boxes with w = x_max - x_min + 1. Here boxes are fractions,
    so the +1 is dropped, as in ``box_relation_geometry``.
    """
    batch_size = boxes.size(0)
    x_min, y_min, x_max, y_max = torch.chunk(boxes, 4, dim=-1)
    cx, cy = (x_min + x_max) * 0.5, (y_min + y_max) * 0.5
    w, h = (x_max - x_min), (y_max - y_min)
    delta_x = torch.log(torch.clamp(torch.abs((cx - cx.view(batch_size, 1, -1)) / w), min=1e-3))
    delta_y = torch.log(torch.clamp(torch.abs((cy - cy.view(batch_size, 1, -1)) / h), min=1e-3))
    delta_w = torch.log(w / w.view(batch_size, 1, -1))
    delta_h = torch.log(h / h.view(batch_size, 1, -1))
    size = delta_h.size()
    position_mat = torch.cat([m.view(size[0], size[1], size[2], 1) for m in (delta_x, delta_y, delta_w, delta_h)], -1)
    feat_range = torch.arange(dim_g / 8)
    dim_mat = 1. / (torch.pow(wave_len, feat_range / (dim_g / 8)))
    position_mat = 100. * position_mat.view(size[0], size[1], size[2], 4, -1)
    mul_mat = (position_mat * dim_mat.view(1, 1, 1, -1)).view(size[0], size[1], size[2], -1)
    return torch.cat((torch.sin(mul_mat), torch.cos(mul_mat)), -1)


def small_config(**changes):
    values = dict(feature_channels=8, d_model=16, n_heads=2, n_layers=2, ff_dim=32, dropout=0.0, max_length=12)
    values.update(changes)
    return ModelConfig(**values)


class GeometryTests(unittest.TestCase):
    def test_relation_geometry_by_hand(self):
        boxes = torch.tensor([[[0.0, 0.0, 0.5, 0.5], [0.5, 0.25, 1.0, 1.0]]])
        g = box_relation_geometry(boxes)
        # Box 0: center (0.25, 0.25), size 0.5 x 0.5. Box 1: center (0.75, 0.625), size 0.5 x 0.75.
        self.assertAlmostEqual(float(g[0, 0, 1, 0]), math.log(0.5 / 0.5), places=6)
        self.assertAlmostEqual(float(g[0, 0, 1, 1]), math.log(0.375 / 0.5), places=6)
        self.assertAlmostEqual(float(g[0, 0, 1, 2]), math.log(0.5 / 0.5), places=6)
        self.assertAlmostEqual(float(g[0, 0, 1, 3]), math.log(0.5 / 0.75), places=6)
        self.assertAlmostEqual(float(g[0, 1, 0, 1]), math.log(0.375 / 0.75), places=6)  # divides by the query box
        self.assertAlmostEqual(float(g[0, 1, 1, 0]), math.log(1e-3), places=6)  # same box: clamped distance

    def test_embedding_matches_the_ort_release(self):
        torch.manual_seed(3)
        corners = torch.rand(2, 5, 2) * 0.6
        boxes = torch.cat((corners, corners + 0.05 + torch.rand(2, 5, 2) * 0.35), dim=-1)
        ours = sinusoid_geometry_embedding(box_relation_geometry(boxes))
        reference = ort_reference_embedding(boxes)
        self.assertEqual(tuple(ours.shape), (2, 5, 5, 64))
        torch.testing.assert_close(ours, reference, rtol=1e-5, atol=1e-5)

    def test_grid_cell_boxes_follow_flatten_order(self):
        boxes = grid_cell_boxes(2, 3)
        self.assertEqual(tuple(boxes.shape), (6, 4))
        torch.testing.assert_close(boxes[1], torch.tensor([1 / 3, 0.0, 2 / 3, 0.5]))
        torch.testing.assert_close(boxes[3], torch.tensor([0.0, 0.5, 1 / 3, 1.0]))

    def test_nonpositive_box_is_rejected(self):
        with self.assertRaises(ValueError):
            box_relation_geometry(torch.tensor([[[0.2, 0.2, 0.2, 0.5]]]))


class EncoderViewTests(unittest.TestCase):
    def test_resize_and_center_crop_match_torchvision(self):
        from PIL import Image
        from torchvision.transforms import functional as F
        for width, height in [(500, 375), (375, 500), (500, 333), (333, 500), (640, 427), (256, 256), (499, 281)]:
            image = Image.new("RGB", (width, height))
            resized = F.resize(image, 256)
            self.assertEqual(resized.size, resized_size(width, height))
            # Index image: the value at each pixel is its column (or row). Crop it as CenterCrop does.
            columns = torch.arange(resized.size[0]).repeat(resized.size[1], 1)[None]
            rows = torch.arange(resized.size[1])[:, None].repeat(1, resized.size[0])[None]
            left, top, right, bottom = encoder_view(width, height)
            scale_x, scale_y = width / resized.size[0], height / resized.size[1]
            self.assertEqual(int(F.center_crop(columns, [224])[0, 0, 0]), round(left / scale_x))
            self.assertEqual(int(F.center_crop(rows, [224])[0, 0, 0]), round(top / scale_y))
            self.assertAlmostEqual((right - left) / scale_x, 224.0, places=6)
            self.assertAlmostEqual((bottom - top) / scale_y, 224.0, places=6)


def copy_grid_weights(grid_model, region_model):
    """Copy a Captioner's weights into a RegionCaptioner with the same sizes."""
    source = grid_model.state_dict()
    target = region_model.state_dict()
    for name in target:
        if name.startswith(("size_position", "box_classifier", "visual_relation.geometry_weight")):
            continue
        if name.startswith("visual_relation.") and not region_model.options.relation:
            continue  # allocated but unused in the plain arm
        if name == "center_position.weight":
            target[name] = source["grid_position.weight"].clone()
        elif name == "feature_projection.weight":
            target[name] = source[name].reshape(target[name].shape).clone()
        elif name.startswith("visual_relation.") and name not in source:
            raise KeyError(name)
        else:
            target[name] = source[name].clone()
    target["size_position.weight"].zero_()
    region_model.load_state_dict(target)


class RegionCaptionerTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.tokens = torch.tensor([[1, 4, 7, 2, 0], [1, 9, 5, 8, 2]])

    def grid_as_regions(self, features):
        """Regions whose centers sit at the grid model's coordinates, so both models see the same input."""
        batch, channels, height, width = features.shape
        coordinates = spatial_coordinates(height, width, features.device, features.dtype).reshape(-1, 2)
        centers = (coordinates + 1) / 2
        half = 0.05
        boxes = torch.cat((centers - half, centers + half), dim=-1).expand(batch, -1, -1)
        valid = torch.ones(batch, height * width, dtype=torch.bool)
        return pack_regions(features.flatten(2).transpose(1, 2), boxes, valid)

    def test_region_model_reproduces_the_tested_grid_model(self):
        features = torch.randn(2, 8, 3, 4)
        for variant, options in (("plain", RegionOptions(relation=False, geometry=False)),
                                 ("relation_only", RegionOptions(relation=True, geometry=False))):
            with self.subTest(variant=variant):
                config = small_config(use_relation_geometry=False)
                grid = Captioner(23, 0, config, variant=variant).eval()
                region = RegionCaptioner(23, 0, config, options).eval()
                copy_grid_weights(grid, region)
                expected = grid(features, self.tokens)
                actual = region(self.grid_as_regions(features), self.tokens)
                torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)

    def make_packed(self, count=4, pad=0, channels=8, batch=2):
        corners = torch.rand(batch, count, 2) * 0.5
        boxes = torch.cat((corners, corners + 0.1 + torch.rand(batch, count, 2) * 0.4), dim=-1)
        boxes[:, 0] = torch.tensor([0.0, 0.0, 1.0, 1.0])
        features = torch.randn(batch, count, channels)
        valid = torch.ones(batch, count, dtype=torch.bool)
        if pad:
            features = torch.cat((features, 50 * torch.randn(batch, pad, channels)), dim=1)
            boxes = torch.cat((boxes, torch.tensor([0.0, 0.0, 1.0, 1.0]).expand(batch, pad, 4)), dim=1)
            valid = torch.cat((valid, torch.zeros(batch, pad, dtype=torch.bool)), dim=1)
        return pack_regions(features, boxes, valid)

    def test_padding_regions_change_nothing(self):
        torch.manual_seed(5)
        packed = self.make_packed(count=4)
        padded = torch.cat((packed, self.make_packed(count=4, pad=3)[:, 4:]), dim=1)
        for options in (RegionOptions(relation=True, geometry=False), RegionOptions(relation=True, geometry=True),
                        RegionOptions(relation=False, geometry=False)):
            with self.subTest(options=options):
                model = RegionCaptioner(23, 0, small_config(), options).eval()
                torch.testing.assert_close(model(padded, self.tokens), model(packed, self.tokens),
                                           rtol=1e-5, atol=1e-5)

    def test_geometry_changes_attention_and_gets_gradients(self):
        packed = self.make_packed(count=5)
        torch.manual_seed(17)
        content = RegionCaptioner(23, 0, small_config(), RegionOptions(geometry=False))
        torch.manual_seed(17)
        geometry = RegionCaptioner(23, 0, small_config(), RegionOptions(geometry=True))
        for (name, a), (_, b) in zip(content.named_parameters(), geometry.named_parameters()):
            torch.testing.assert_close(a, b, msg=f"initial weights differ at {name}")
        self.assertFalse(torch.allclose(content(packed, self.tokens), geometry(packed, self.tokens)))
        geometry(packed, self.tokens).sum().backward()
        self.assertGreater(geometry.visual_relation.geometry_weight.weight.grad.abs().sum().item(), 0)
        self.assertNotIn("visual_relation.geometry_weight.weight", content.active_parameter_names())
        self.assertIn("visual_relation.geometry_weight.weight", geometry.active_parameter_names())

    def test_causal_prefix_is_invariant_to_future_tokens(self):
        model = RegionCaptioner(23, 0, small_config(), RegionOptions()).eval()
        packed = self.make_packed()
        changed = self.tokens.clone()
        changed[:, 3] = torch.tensor([11, 12])
        torch.testing.assert_close(model(packed, self.tokens)[:, :3], model(packed, changed)[:, :3])

    def test_greedy_equals_one_beam_and_whole_view_is_required(self):
        model = RegionCaptioner(23, 0, small_config(), RegionOptions()).eval()
        packed = self.make_packed(count=3, pad=2)
        greedy = model.generate(packed, bos_id=1, eos_id=2, max_new_tokens=6)
        beam = model.generate_beam(packed, bos_id=1, eos_id=2, num_beams=1, max_new_tokens=6)
        torch.testing.assert_close(beam, greedy[:, :beam.shape[1]])
        self.assertTrue(torch.all(greedy[:, beam.shape[1]:] == 0))
        broken = packed.clone()
        broken[:, 0, -1] = 0
        with self.assertRaises(ValueError):
            model(broken, self.tokens)

    def test_box_classifier_is_only_active_with_classify(self):
        model = RegionCaptioner(23, 0, small_config(), RegionOptions(classify=False))
        self.assertNotIn("box_classifier.weight", model.active_parameter_names())
        model = RegionCaptioner(23, 0, small_config(), RegionOptions(classify=True, num_classes=7))
        logits, regions = model(self.make_packed(), self.tokens, return_regions=True)
        self.assertEqual(tuple(model.classify_boxes(regions).shape), (2, 4, 7))


def toy_records():
    return [
        {"image_id": "train_a", "split": "train", "image_path": "unused-a",
         "references": ["red ball near dog"] * 5, "sha256": "a" * 64},
        {"image_id": "train_b", "split": "train", "image_path": "unused-b",
         "references": ["blue ball near cat"] * 5, "sha256": "b" * 64},
        {"image_id": "val_a", "split": "val", "image_path": "unused-c",
         "references": ["red ball near cat"] * 5, "sha256": "c" * 64},
    ]


class RegionTrainingTests(unittest.TestCase):
    def toy_regions(self, records):
        torch.manual_seed(2)
        regions = {}
        for index, record in enumerate(records):
            boxes = torch.tensor([[0.0, 0.0, 1.0, 1.0], [0.1, 0.1, 0.5, 0.6], [0.0, 0.0, 1.0, 1.0]])
            valid = torch.tensor([True, True, False])
            packed = pack_regions(torch.randn(1, 3, 8), boxes[None], valid[None])[0]
            labels = torch.tensor([IGNORE_LABEL, index % 2, IGNORE_LABEL])
            regions[record["image_id"]] = {"packed": packed, "labels": labels}
        return regions

    def test_fit_reload_predict_and_cache_round_trip(self):
        records = toy_records()
        vocab = build_vocab(records[:2])
        regions = self.toy_regions(records)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            meta = save_region_cache(root / "cache.pt", regions, records, {"note": "toy"})
            loaded, loaded_meta = load_region_cache(root / "cache.pt", records)
            self.assertEqual(loaded_meta["cache_file_sha256"], meta["cache_file_sha256"])
            with self.assertRaises(ValueError):
                load_region_cache(root / "cache.pt", records[:2])
            options = RegionOptions(classify=True, num_classes=2)
            model, result = fit_region_condition(loaded, records[:2], records[2:], vocab, root / "run",
                                                 small_config(), options, epochs=2, batch_size=4, max_length=10,
                                                 learning_rate=1e-3)
            self.assertEqual(result["status"], "complete")
            self.assertIn("validation_box_accuracy", result["epochs"][0])
            self.assertEqual(result["metadata"]["selection_metric"].split(" (")[0],
                             "minimum validation next-token cross entropy")
            reloaded, _, checkpoint = load_region_run(root / "run")
            self.assertEqual(checkpoint["best_epoch"], result["best_epoch"])
            for a, b in zip(model.state_dict().values(), reloaded.state_dict().values()):
                torch.testing.assert_close(a, b)
            captions = predict_region_records(reloaded, loaded, records[2:], vocab, num_beams=2, max_new_tokens=8)
            self.assertEqual(set(captions), {"val_a"})
            with self.assertRaises(ValueError):
                fit_region_condition(loaded, records, records[2:], vocab, root / "run2", small_config(), options)
            test_record = {**records[0], "split": "test"}
            with self.assertRaises(ValueError):
                fit_region_condition(loaded, [test_record], records[2:], vocab, root / "run3", small_config(), options)


if __name__ == "__main__":
    unittest.main()


class CellRegionTests(unittest.TestCase):
    """The GR and GB control arms: grid cells as regions, with or without the detected boxes."""

    def test_layout_features_boxes_and_labels(self):
        from captionbench.custom.region_data import cell_regions

        channels = 4
        grid = torch.arange(channels * 2 * 2, dtype=torch.float32).reshape(channels, 2, 2)
        features = torch.randn(1, 3, channels)
        boxes = torch.tensor([[[0.0, 0.0, 1.0, 1.0], [0.1, 0.1, 0.5, 0.6], [0.0, 0.0, 1.0, 1.0]]])
        valid = torch.tensor([[True, True, False]])
        packed = pack_regions(features, boxes, valid)[0]
        regions = {"a": {"packed": packed, "labels": torch.tensor([IGNORE_LABEL, 7, IGNORE_LABEL])}}
        cells_only = cell_regions({"a": grid}, regions, include_boxes=False)["a"]
        with_boxes = cell_regions({"a": grid}, regions, include_boxes=True)["a"]
        self.assertEqual(tuple(cells_only["packed"].shape), (1 + 4, channels + 5))
        self.assertEqual(tuple(with_boxes["packed"].shape), (1 + 2 + 4, channels + 5))
        self.assertTrue(torch.equal(cells_only["packed"][0], packed[0]))  # whole view first
        self.assertTrue(torch.equal(with_boxes["packed"][1:3], packed[1:3]))  # boxes and padding kept
        cells = cells_only["packed"][1:]
        self.assertTrue(torch.equal(cells[:, :channels], grid.flatten(1).T))  # row-major cells
        self.assertTrue(torch.equal(cells[:, channels:channels + 4], grid_cell_boxes(2, 2)))
        self.assertTrue(bool((cells[:, channels + 4] == 1).all()))
        self.assertTrue(bool((with_boxes["labels"] == IGNORE_LABEL).all()))

    def test_coarse_tiles_are_block_means_with_tile_boxes(self):
        from captionbench.custom.region_data import cell_regions

        channels = 3
        grid = torch.randn(channels, 8, 8)
        packed = pack_regions(torch.randn(1, 1, channels), torch.tensor([[[0.0, 0.0, 1.0, 1.0]]]),
                              torch.tensor([[True]]))[0]
        regions = {"a": {"packed": packed, "labels": torch.tensor([IGNORE_LABEL])}}
        for side in (2, 4):
            tiles = cell_regions({"a": grid}, regions, include_boxes=False, cells_per_side=side)["a"]["packed"]
            self.assertEqual(tuple(tiles.shape), (1 + side * side, channels + 5))
            block = 8 // side
            # Row-major tile order: tile (row 1, column 0) is the block below the top-left block.
            self.assertTrue(torch.allclose(tiles[1, :channels], grid[:, :block, :block].mean(dim=(1, 2))))
            self.assertTrue(torch.allclose(tiles[1 + side, :channels], grid[:, block:2 * block, :block].mean(dim=(1, 2))))
            self.assertTrue(torch.equal(tiles[1:, channels:channels + 4], grid_cell_boxes(side, side)))
            self.assertTrue(torch.allclose(tiles[1:, :channels].mean(0), grid.mean(dim=(1, 2)), atol=1e-6))
        same = cell_regions({"a": grid}, regions, include_boxes=False, cells_per_side=8)["a"]["packed"]
        self.assertTrue(torch.equal(same, cell_regions({"a": grid}, regions, include_boxes=False)["a"]["packed"]))
        with self.assertRaises(ValueError):
            cell_regions({"a": grid}, regions, include_boxes=False, cells_per_side=3)

    def test_object_cells_keep_box_cells_and_pool_the_rest(self):
        from captionbench.custom.region_data import object_cell_mask, object_cell_regions

        channels = 3
        grid = torch.randn(channels, 8, 8)
        # Two boxes in the top-left quarter; their joining box adds the cells between them.
        boxes = torch.tensor([[[0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 0.2, 0.2], [0.3, 0.3, 0.45, 0.45],
                               [0.0, 0.0, 1.0, 1.0]]])
        packed = pack_regions(torch.randn(1, 4, channels), boxes, torch.tensor([[True, True, True, False]]))[0]
        regions = {"a": {"packed": packed, "labels": torch.tensor([IGNORE_LABEL, 1, 2, IGNORE_LABEL])}}
        mask = object_cell_mask([[0.0, 0.0, 0.2, 0.2], [0.3, 0.3, 0.45, 0.45]], 8, 8)
        self.assertTrue(bool(mask[:4, :4].all()))  # the joining box covers cells 0 to 3 in both directions
        self.assertEqual(int(mask.sum()), 16)
        self.assertEqual(int(object_cell_mask([[0.0, 0.0, 0.2, 0.2], [0.3, 0.3, 0.45, 0.45]], 8, 8,
                                              interaction=False).sum()), 8)
        out = object_cell_regions({"a": grid}, regions)["a"]["packed"]
        self.assertEqual(tuple(out.shape), (1 + 64 + 4, channels + 5))
        self.assertTrue(torch.equal(out[0], packed[0]))  # whole view first
        valid = out[:, channels + 4] > 0.5
        self.assertEqual(int(valid.sum()), 1 + 16 + 3)  # whole view, 16 object cells, 3 background quarters
        cells = out[1:17]
        self.assertTrue(torch.equal(cells[:, :channels], grid.flatten(1).T[mask.flatten()]))
        self.assertTrue(torch.equal(cells[:, channels:channels + 4], grid_cell_boxes(8, 8)[mask.flatten()]))
        background = out[17:20]
        self.assertTrue(torch.allclose(background[0, :channels], grid[:, :4, 4:].mean(dim=(1, 2))))
        self.assertTrue(torch.allclose(background[2, :channels], grid[:, 4:, 4:].mean(dim=(1, 2))))
        self.assertEqual(background[:, channels:channels + 4].tolist(),
                         [[0.5, 0.0, 1.0, 0.5], [0.0, 0.5, 0.5, 1.0], [0.5, 0.5, 1.0, 1.0]])
        self.assertFalse(bool(valid[20:].any()))
        no_boxes = {"b": {"packed": pack_regions(torch.randn(1, 2, channels), boxes[:, :2],
                                                 torch.tensor([[True, False]]))[0],
                          "labels": torch.tensor([IGNORE_LABEL, IGNORE_LABEL])}}
        only_background = object_cell_regions({"b": grid}, no_boxes)["b"]["packed"]
        self.assertEqual(int((only_background[:, channels + 4] > 0.5).sum()), 1 + 4)

    def test_model_runs_on_cell_regions(self):
        from captionbench.custom.region_data import cell_regions

        config = small_config()
        grid = torch.randn(config.feature_channels, 8, 8)
        packed = pack_regions(torch.randn(1, 2, config.feature_channels),
                              torch.tensor([[[0.0, 0.0, 1.0, 1.0], [0.2, 0.2, 0.6, 0.7]]]),
                              torch.tensor([[True, True]]))[0]
        merged = cell_regions({"a": grid}, {"a": {"packed": packed, "labels": torch.zeros(2, dtype=torch.long)}},
                              include_boxes=True)["a"]["packed"]
        torch.manual_seed(0)
        model = RegionCaptioner(20, 0, config, RegionOptions(relation=True, geometry=True, num_classes=5)).eval()
        logits = model(merged[None], torch.tensor([[1, 5, 6]]))
        self.assertEqual(tuple(logits.shape), (1, 3, 20))
        self.assertTrue(bool(torch.isfinite(logits).all()))
