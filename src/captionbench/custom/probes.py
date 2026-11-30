"""Inference-time probes of trained region-study decoders.

N1, object swap. Replace the visual evidence of one detected object class with
the evidence of another object from a donor image, keep everything else, and
check whether the caption's object word follows the swap.

* Box arms: each target region gets the donor's top-box feature. The box
  coordinates and the whole-view region stay unchanged, so the whole-view
  region still carries the original object.
* Grid arms: the cells whose centers lie inside a target box get the donor box
  content, resampled with RoIAlign to the size of the covered block.

The caller chooses the target regions (the top box, or every box of its class).

N2, geometry permutation. Keep every feature and give the regions the wrong
positions.

* Scope "relation": only the relation block sees the permuted positions. For box
  arms, the boxes inside the ORT geometry term are permuted among the object
  regions. For the grid arm G, the cells of the fixed grid geometry bias are
  permuted. Arms without a geometry term (P, C, BC) cannot change, so they are
  exact negative controls.
* Scope "all": every position input is permuted. For box arms, the object boxes
  are permuted in the packed input, so the region embedding and the relation
  block both see them. For grid arms, the feature cells are shuffled, which is
  the same as permuting every position input.

None of these probes change a trained weight. They only change the input.
"""

from contextlib import contextmanager
import math

import torch
from torch import nn

from .models import Captioner, VisualRelationBlock
from .regions import BOX_FIELDS


def derangement(count, generator):
    """A random permutation of range(count) with no fixed point. Needs count >= 2."""
    if count < 2:
        raise ValueError("A derangement needs at least two items.")
    identity = torch.arange(count)
    while True:
        order = torch.randperm(count, generator=generator)
        if not (order == identity).any():
            return order


def object_indices(packed, channels):
    """Indices of the valid object regions (region 0 is the whole view) in one [N, C+5] packed tensor."""
    if packed.ndim != 2 or packed.shape[-1] != channels + BOX_FIELDS:
        raise ValueError(f"Expected one image's packed regions of shape [N, {channels}+{BOX_FIELDS}].")
    valid = packed[:, channels + 4] > 0.5
    return torch.nonzero(valid[1:]).flatten() + 1


def permute_object_boxes(packed, channels, generator):
    """Derange the boxes of the object regions of one image. Region 0, padding and features stay.

    Returns the new tensor and whether it changed (an image needs two object boxes).
    """
    objects = object_indices(packed, channels)
    result = packed.clone()
    if len(objects) < 2:
        return result, False
    order = derangement(len(objects), generator)
    result[objects, channels:channels + 4] = packed[objects[order], channels:channels + 4]
    return result, True


def with_relation_boxes(packed, relation_boxes):
    """Append the boxes that the relation block should see: [N, C+5] -> [N, C+9]."""
    if relation_boxes.shape != (*packed.shape[:-1], 4):
        raise ValueError("relation_boxes must have one box per region.")
    return torch.cat((packed, relation_boxes.to(packed.dtype)), dim=-1)


class RelationBoxOverride(nn.Module):
    """Run a ``RegionCaptioner`` with other boxes inside its relation block only.

    The input is a packed region tensor with 4 more values per region (see
    ``with_relation_boxes``). The region embedding uses the packed boxes. The
    ORT geometry term uses the appended boxes. Greedy decoding reuses
    ``Captioner.generate``, so the override follows every row of the batch.
    """

    generate = Captioner.generate

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.config, self.vocab_size, self.pad_id = model.config, model.vocab_size, model.pad_id

    def forward(self, extended, tokens):
        packed, relation_boxes = extended[..., :-4], extended[..., -4:]

        def swap(module, args):
            regions, _, valid = args
            return regions, relation_boxes, valid

        handle = self.model.visual_relation.register_forward_pre_hook(swap)
        try:
            return self.model(packed, tokens)
        finally:
            handle.remove()


@contextmanager
def permuted_grid_geometry(model, order):
    """Make the grid relation block compute its geometry bias for permuted cells.

    The bias for query cell i and key cell j becomes the bias of cells order[i]
    and order[j]. The block's features and every other input stay the same.
    """
    block = model.visual_relation
    base = VisualRelationBlock.relative_geometry

    def relative_geometry(height, width, device, dtype):
        geometry = base(height, width, device, dtype)
        index = order.to(device)
        return geometry[index][:, index]

    block.relative_geometry = relative_geometry
    try:
        yield
    finally:
        del block.relative_geometry


def shuffle_grid_cells(grid, order):
    """Move the feature of cell order[i] to cell i, for a [C, H, W] grid."""
    channels, height, width = grid.shape
    return grid.reshape(channels, -1)[:, order].reshape(channels, height, width)


def covered_cells(box, height, width):
    """Half-open rows and columns of the cells whose centers lie inside a box.

    A box is [x1, y1, x2, y2] in fractions of the view. A box too small to
    contain a cell center covers the one cell under its center.
    """
    x1, y1, x2, y2 = (float(value) for value in box)

    def span(low, high, size):
        first = max(0, math.ceil(low * size - 0.5))
        last = min(size, math.floor(high * size - 0.5) + 1)
        if last <= first:
            first = min(size - 1, int((low + high) / 2 * size))
            last = first + 1
        return first, last

    rows, columns = span(y1, y2, height), span(x1, x2, width)
    return rows[0], rows[1], columns[0], columns[1]


def swap_grid_cells(grid, boxes, donor_grid, donor_box):
    """Replace the cells under each box with the donor box content, resampled to fit.

    Returns the new [C, H, W] grid and the number of cells replaced.
    """
    from torchvision.ops import roi_align

    channels, height, width = grid.shape
    result = grid.clone()
    replaced = torch.zeros(height, width, dtype=torch.bool)
    x1, y1, x2, y2 = (float(value) for value in donor_box)
    roi = torch.tensor([[0.0, x1 * width, y1 * height, x2 * width, y2 * height]], dtype=grid.dtype)
    for box in boxes:
        top, bottom, left, right = covered_cells(box, height, width)
        patch = roi_align(donor_grid[None], roi, output_size=(bottom - top, right - left), spatial_scale=1.0,
                          sampling_ratio=2, aligned=True)[0]
        result[:, top:bottom, left:right] = patch
        replaced[top:bottom, left:right] = True
    return result, int(replaced.sum())


def swap_region_features(packed, channels, targets, donor_feature):
    """Give the listed regions of one image the donor feature. Boxes and validity stay."""
    result = packed.clone()
    result[targets, :channels] = donor_feature.to(packed.dtype)
    return result


__all__ = ["derangement", "object_indices", "permute_object_boxes", "with_relation_boxes", "RelationBoxOverride",
           "permuted_grid_geometry", "shuffle_grid_cells", "covered_cells", "swap_grid_cells",
           "swap_region_features"]
