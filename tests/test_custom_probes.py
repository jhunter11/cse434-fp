"""Offline checks for the N1 and N2 inference probes. They do not measure caption quality."""
import unittest

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from captionbench.custom.models import Captioner, ModelConfig
from captionbench.custom.probes import (RelationBoxOverride, covered_cells, derangement, object_indices,
                                        permute_object_boxes, permuted_grid_geometry, shuffle_grid_cells,
                                        swap_grid_cells, swap_region_features, with_relation_boxes)
from captionbench.custom.regions import RegionCaptioner, RegionOptions, pack_regions

CHANNELS = 8


def small_config(**changes):
    values = dict(feature_channels=CHANNELS, d_model=16, n_heads=2, n_layers=2, ff_dim=32, dropout=0.0,
                  max_length=12)
    values.update(changes)
    return ModelConfig(**values)


def toy_regions(batch=3, count=6, seed=0):
    """Packed regions: region 0 is the whole view, then 1 to 4 object boxes, then padding."""
    generator = torch.Generator().manual_seed(seed)
    features = torch.randn(batch, count, CHANNELS, generator=generator)
    corners = torch.rand(batch, count, 2, generator=generator) * 0.5
    sizes = torch.rand(batch, count, 2, generator=generator) * 0.4 + 0.1
    boxes = torch.cat((corners, corners + sizes), dim=-1)
    boxes[:, 0] = torch.tensor([0.0, 0.0, 1.0, 1.0])
    valid = torch.zeros(batch, count, dtype=torch.bool)
    for row, objects in enumerate((4, 1, 2)[:batch]):
        valid[row, :objects + 1] = True
    boxes[~valid] = torch.tensor([0.0, 0.0, 1.0, 1.0])
    features[~valid] = 0.0
    return pack_regions(features, boxes, valid)


def region_model(geometry, seed=3):
    torch.manual_seed(seed)
    options = RegionOptions(relation=True, geometry=geometry, num_classes=5)
    return RegionCaptioner(20, 0, small_config(), options).eval()


class DerangementTests(unittest.TestCase):
    def test_no_fixed_point(self):
        generator = torch.Generator().manual_seed(1)
        for count in (2, 3, 5, 16):
            for _ in range(20):
                order = derangement(count, generator)
                self.assertEqual(sorted(order.tolist()), list(range(count)))
                self.assertFalse((order == torch.arange(count)).any())
        with self.assertRaises(ValueError):
            derangement(1, generator)


class BoxPermutationTests(unittest.TestCase):
    def test_only_object_boxes_move(self):
        packed = toy_regions()
        generator = torch.Generator().manual_seed(2)
        for row, expected in ((0, True), (1, False), (2, True)):
            moved, changed = permute_object_boxes(packed[row], CHANNELS, generator)
            self.assertEqual(changed, expected)
            self.assertTrue(torch.equal(moved[:, :CHANNELS], packed[row, :, :CHANNELS]))
            self.assertTrue(torch.equal(moved[:, CHANNELS + 4], packed[row, :, CHANNELS + 4]))
            self.assertTrue(torch.equal(moved[0], packed[row, 0]))  # whole view
            objects = object_indices(packed[row], CHANNELS)
            padding = [index for index in range(packed.shape[1]) if index and index not in objects.tolist()]
            self.assertTrue(torch.equal(moved[padding], packed[row, padding]))
            before = sorted(map(tuple, packed[row, objects, CHANNELS:CHANNELS + 4].tolist()))
            after = sorted(map(tuple, moved[objects, CHANNELS:CHANNELS + 4].tolist()))
            self.assertEqual(before, after)
            if expected:
                self.assertFalse(torch.equal(moved, packed[row]))


class RelationOverrideTests(unittest.TestCase):
    def setUp(self):
        self.packed = toy_regions()
        self.tokens = torch.tensor([[1, 5, 6, 7], [1, 8, 9, 0], [1, 4, 0, 0]])
        generator = torch.Generator().manual_seed(4)
        self.moved = torch.stack([permute_object_boxes(row, CHANNELS, generator)[0] for row in self.packed])
        self.moved_boxes = self.moved[..., CHANNELS:CHANNELS + 4]
        self.same_boxes = self.packed[..., CHANNELS:CHANNELS + 4]

    def test_same_boxes_reproduce_the_model_exactly(self):
        model = region_model(geometry=True)
        wrapped = RelationBoxOverride(model)
        with torch.no_grad():
            plain = model(self.packed, self.tokens)
            same = wrapped(with_relation_boxes(self.packed, self.same_boxes), self.tokens)
        self.assertTrue(torch.equal(plain, same))

    def test_relation_block_receives_the_override_and_embedding_does_not(self):
        model = region_model(geometry=True)
        seen = {}
        model.visual_relation.register_forward_hook(lambda module, args, output: seen.update(boxes=args[1]))
        with torch.no_grad():
            RelationBoxOverride(model)(with_relation_boxes(self.packed, self.moved_boxes), self.tokens)
        self.assertTrue(torch.equal(seen["boxes"], self.moved_boxes))
        self.assertEqual(len(model.visual_relation._forward_pre_hooks), 0)  # the swap hook is removed

    def test_geometry_arm_changes_and_content_arm_does_not(self):
        for geometry, should_change in ((True, True), (False, False)):
            model = region_model(geometry=geometry)
            with torch.no_grad():
                plain = model(self.packed, self.tokens)
                moved = RelationBoxOverride(model)(with_relation_boxes(self.packed, self.moved_boxes), self.tokens)
            self.assertEqual(not torch.equal(plain, moved), should_change)

    def test_greedy_decoding_runs_through_the_override(self):
        model = region_model(geometry=True)
        wrapped = RelationBoxOverride(model)
        same = wrapped.generate(with_relation_boxes(self.packed, self.same_boxes), 1, 2, max_new_tokens=6)
        self.assertTrue(torch.equal(same, model.generate(self.packed, 1, 2, max_new_tokens=6)))


class GridProbeTests(unittest.TestCase):
    def setUp(self):
        generator = torch.Generator().manual_seed(5)
        self.features = torch.randn(2, CHANNELS, 4, 4, generator=generator)
        self.tokens = torch.tensor([[1, 5, 6], [1, 7, 0]])
        self.order = derangement(16, torch.Generator().manual_seed(6))

    def grid_model(self, geometry):
        torch.manual_seed(7)
        return Captioner(20, 0, small_config(use_relation_geometry=geometry), variant="relation_only").eval()

    def test_identity_order_changes_nothing(self):
        model = self.grid_model(geometry=True)
        with torch.no_grad():
            plain = model(self.features, self.tokens)
            with permuted_grid_geometry(model, torch.arange(16)):
                same = model(self.features, self.tokens)
        self.assertTrue(torch.equal(plain, same))

    def test_geometry_permutation_changes_g_only_and_is_undone(self):
        for geometry, should_change in ((True, True), (False, False)):
            model = self.grid_model(geometry)
            with torch.no_grad():
                plain = model(self.features, self.tokens)
                with permuted_grid_geometry(model, self.order):
                    moved = model(self.features, self.tokens)
                after = model(self.features, self.tokens)
            self.assertEqual(not torch.equal(plain, moved), should_change)
            self.assertTrue(torch.equal(plain, after))
            self.assertNotIn("relative_geometry", model.visual_relation.__dict__)

    def test_cell_shuffle_is_a_permutation(self):
        grid = self.features[0]
        shuffled = shuffle_grid_cells(grid, self.order)
        inverse = torch.argsort(self.order)
        self.assertTrue(torch.equal(shuffle_grid_cells(shuffled, inverse), grid))
        self.assertTrue(torch.equal(shuffled.reshape(CHANNELS, -1)[:, 0], grid.reshape(CHANNELS, -1)[:, self.order[0]]))


class SwapTests(unittest.TestCase):
    def test_covered_cells(self):
        self.assertEqual(covered_cells([0.0, 0.0, 1.0, 1.0], 8, 8), (0, 8, 0, 8))
        self.assertEqual(covered_cells([0.25, 0.25, 0.5, 0.5], 8, 8), (2, 4, 2, 4))
        self.assertEqual(covered_cells([0.5, 0.0, 1.0, 0.25], 8, 8), (0, 2, 4, 8))
        # Too small to hold a cell center: the cell under the box center.
        self.assertEqual(covered_cells([0.33, 0.33, 0.36, 0.36], 8, 8), (2, 3, 2, 3))

    def test_grid_swap_pastes_donor_content_only_under_the_box(self):
        grid = torch.zeros(CHANNELS, 8, 8)
        donor = torch.full((CHANNELS, 8, 8), 3.0)
        swapped, count = swap_grid_cells(grid, [[0.25, 0.25, 0.5, 0.75]], donor, [0.0, 0.0, 0.5, 0.5])
        self.assertEqual(count, 2 * 4)
        self.assertTrue(torch.allclose(swapped[:, 2:6, 2:4], torch.full((CHANNELS, 4, 2), 3.0)))
        mask = torch.ones(8, 8, dtype=torch.bool)
        mask[2:6, 2:4] = False
        self.assertTrue(torch.equal(swapped[:, mask], grid[:, mask]))

    def test_region_swap_changes_target_features_only(self):
        packed = toy_regions()[0]
        donor = torch.full((CHANNELS,), 9.0)
        swapped = swap_region_features(packed, CHANNELS, torch.tensor([1, 3]), donor)
        self.assertTrue(torch.equal(swapped[[1, 3], :CHANNELS], donor.expand(2, -1)))
        keep = [0, 2, 4, 5]
        self.assertTrue(torch.equal(swapped[keep], packed[keep]))
        self.assertTrue(torch.equal(swapped[:, CHANNELS:], packed[:, CHANNELS:]))


if __name__ == "__main__":
    unittest.main()
