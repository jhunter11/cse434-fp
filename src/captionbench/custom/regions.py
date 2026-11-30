"""Caption decoders over detected object boxes, with box relations and per-box classes.

The visual input is a set of regions instead of a feature grid. Each region is
one detected object box, plus one region for the whole view. A region carries a
frozen visual feature (RoIAlign over frozen DINOv2 patch tokens), its box, and a
validity flag. Regions are packed into one tensor so the existing greedy and beam
decoders of ``Captioner`` run unchanged:

    packed[b, n] = [feature (C values), x1, y1, x2, y2, valid]

Box coordinates are fractions of the 224-pixel encoder view, with x to the right
and y downward. Region 0 is always the whole view [0, 0, 1, 1].

Three mechanisms can be switched on separately:

* a content relation block: self-attention among the regions;
* box geometry inside that block, as in the Object Relation Transformer
  (Herdade et al., NeurIPS 2019, after Hu et al., CVPR 2018);
* a per-box classification head trained against the detector's class label.

All decoder weights start from scratch. The detector and the encoder stay frozen.
"""

from dataclasses import dataclass
import math

import torch
from torch import nn

from .models import (CaptionDecoderLayer, CausalSelfAttention, Captioner, ModelConfig, masked_softmax,
                     spatial_coordinates)

WHOLE_VIEW_INDEX = 0
BOX_FIELDS = 5  # x1, y1, x2, y2, valid


@dataclass(frozen=True)
class RegionOptions:
    """Switches of the region model. ``ModelConfig`` holds every shared size."""
    relation: bool = True
    geometry: bool = True
    classify: bool = False
    num_classes: int = 80
    geometry_dim: int = 64
    wave_length: float = 1000.0

    def __post_init__(self):
        if self.geometry and not self.relation:
            raise ValueError("Box geometry acts inside the relation block, so it needs relation=True.")
        if self.num_classes < 1 or self.geometry_dim < 8 or self.geometry_dim % 8:
            raise ValueError("num_classes must be positive and geometry_dim a positive multiple of 8.")
        if self.wave_length <= 1:
            raise ValueError("wave_length must exceed 1.")


def pack_regions(features, boxes, valid):
    """Pack [B,N,C] features, [B,N,4] boxes and a [B,N] mask into one [B,N,C+5] tensor."""
    if features.ndim != 3 or boxes.shape != (*features.shape[:2], 4) or valid.shape != features.shape[:2]:
        raise ValueError("Expected features [B,N,C], boxes [B,N,4] and valid [B,N].")
    return torch.cat((features, boxes.to(features.dtype), valid.to(features.dtype).unsqueeze(-1)), dim=-1)


def unpack_regions(packed, feature_channels):
    if packed.ndim != 3 or packed.shape[-1] != feature_channels + BOX_FIELDS:
        raise ValueError(f"Packed regions must have shape [B,N,{feature_channels}+{BOX_FIELDS}].")
    features = packed[..., :feature_channels]
    boxes = packed[..., feature_channels:feature_channels + 4]
    valid = packed[..., feature_channels + 4] > 0.5
    return features, boxes, valid


def box_relation_geometry(boxes, eps=1e-3):
    """Relative box geometry of the Object Relation Transformer.

    For a query box i and a key box j, with centers (cx, cy), width w and height h:

        g[i, j] = (log(max(|cx_i - cx_j| / w_i, eps)), log(max(|cy_i - cy_j| / h_i, eps)),
                   log(w_i / w_j), log(h_i / h_j))

    The formula follows ``BoxRelationalEmbedding`` in the ORT release, where the
    division uses the query box size. Boxes are [x1, y1, x2, y2] with positive size.
    Returns [B, N, N, 4].
    """
    x1, y1, x2, y2 = boxes.unbind(-1)
    width, height = (x2 - x1), (y2 - y1)
    if (width <= 0).any() or (height <= 0).any():
        raise ValueError("Every box, including padding, needs a positive width and height.")
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    delta_x = ((cx[:, :, None] - cx[:, None, :]).abs() / width[:, :, None]).clamp_min(eps).log()
    delta_y = ((cy[:, :, None] - cy[:, None, :]).abs() / height[:, :, None]).clamp_min(eps).log()
    delta_w = (width[:, :, None] / width[:, None, :]).log()
    delta_h = (height[:, :, None] / height[:, None, :]).log()
    return torch.stack((delta_x, delta_y, delta_w, delta_h), dim=-1)


def sinusoid_geometry_embedding(geometry, dim=64, wave_length=1000.0):
    """ORT's trigonometric embedding: each of the 4 values gives dim/8 sines and dim/8 cosines.

    Returns [B, N, N, dim], ordered as all sines and then all cosines, as in the release.
    """
    frequencies = dim // 8
    exponent = torch.arange(frequencies, device=geometry.device, dtype=geometry.dtype) / frequencies
    inverse = 1.0 / (wave_length ** exponent)
    angles = (100.0 * geometry).unsqueeze(-1) * inverse  # [B, N, N, 4, dim/8]
    angles = angles.flatten(-2)
    return torch.cat((angles.sin(), angles.cos()), dim=-1)


class RegionRelationBlock(nn.Module):
    """Self-attention among regions with an optional ORT box-geometry weight.

    Content only: A = softmax(QK^T / sqrt(d_head)).
    With geometry: A = softmax(log(max(ReLU(W_G E_ij), 1e-6)) + QK^T / sqrt(d_head)),
    where E_ij is the sinusoid embedding of the relative box geometry.
    Output = LN(regions + W_o A V). Padding regions never act as keys, and their
    outputs are set to zero. The geometry weights are allocated in both settings
    so that a content-only and a geometry run start from the same initial weights.
    """

    def __init__(self, config, options):
        super().__init__()
        self.n_heads = config.n_heads
        self.head_dim = config.d_model // config.n_heads
        self.use_geometry = options.geometry
        self.geometry_dim = options.geometry_dim
        self.wave_length = options.wave_length
        self.qkv = nn.Linear(config.d_model, 3 * config.d_model)
        self.geometry_weight = nn.Linear(options.geometry_dim, config.n_heads)
        self.output = nn.Linear(config.d_model, config.d_model)
        self.norm = nn.LayerNorm(config.d_model)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, regions, boxes, valid, return_attention=False):
        batch, count, width = regions.shape
        query, key, value = self.qkv(regions).chunk(3, dim=-1)
        query, key, value = (
            item.reshape(batch, count, self.n_heads, self.head_dim).transpose(1, 2)
            for item in (query, key, value)
        )
        logits = (query @ key.transpose(-1, -2)) / math.sqrt(self.head_dim)
        if self.use_geometry:
            embedding = sinusoid_geometry_embedding(box_relation_geometry(boxes), self.geometry_dim,
                                                    self.wave_length)
            weight = torch.relu(self.geometry_weight(embedding)).permute(0, 3, 1, 2)
            logits = logits + weight.clamp_min(1e-6).log()
        allowed = valid[:, None, None, :].expand(-1, self.n_heads, count, -1)
        attention = masked_softmax(logits, allowed)
        context = (self.dropout(attention) @ value).transpose(1, 2).reshape(batch, count, width)
        enriched = self.norm(regions + self.dropout(self.output(context))) * valid.unsqueeze(-1)
        return (enriched, attention) if return_attention else enriched


class RegionCrossAttention(nn.Module):
    """Plain text-to-region attention that ignores padding regions.

    With every region valid it computes exactly the ``plain`` cross-attention of ``Captioner``.
    """

    def __init__(self, config):
        super().__init__()
        self.n_heads = config.n_heads
        self.head_dim = config.d_model // config.n_heads
        self.query = nn.Linear(config.d_model, config.d_model)
        self.key = nn.Linear(config.d_model, config.d_model)
        self.value = nn.Linear(config.d_model, config.d_model)
        self.output = nn.Linear(config.d_model, config.d_model)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, hidden, regions, text_valid, region_valid):
        batch, length, width = hidden.shape
        count = regions.shape[1]
        query = self.query(hidden).reshape(batch, length, self.n_heads, self.head_dim).transpose(1, 2)
        key = self.key(regions).reshape(batch, count, self.n_heads, self.head_dim).transpose(1, 2)
        value = self.value(regions).reshape(batch, count, self.n_heads, self.head_dim).transpose(1, 2)
        logits = (query @ key.transpose(-1, -2)) / math.sqrt(self.head_dim)
        allowed = text_valid[:, None, :, None] & region_valid[:, None, None, :]
        attention = masked_softmax(logits, allowed)
        context = (self.dropout(attention) @ value).transpose(1, 2).reshape(batch, length, width)
        return self.output(context) * text_valid.unsqueeze(-1), attention


class RegionDecoderLayer(nn.Module):
    """The ``CaptionDecoderLayer`` order: self-attention, region cross-attention, feed-forward."""

    def __init__(self, config):
        super().__init__()
        self.self_attention = CausalSelfAttention(config)
        self.cross_attention = RegionCrossAttention(config)
        self.self_norm = nn.LayerNorm(config.d_model)
        self.cross_norm = nn.LayerNorm(config.d_model)
        self.feedforward_norm = nn.LayerNorm(config.d_model)
        self.feedforward = nn.Sequential(
            nn.Linear(config.d_model, config.ff_dim), nn.GELU(),
            nn.Dropout(config.dropout), nn.Linear(config.ff_dim, config.d_model),
        )
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, hidden, regions, text_valid, region_valid):
        hidden = hidden + self.dropout(self.self_attention(self.self_norm(hidden), text_valid))
        context, attention = self.cross_attention(self.cross_norm(hidden), regions, text_valid, region_valid)
        hidden = hidden + self.dropout(context)
        hidden = hidden + self.dropout(self.feedforward(self.feedforward_norm(hidden)))
        return hidden * text_valid.unsqueeze(-1), attention


class RegionCaptioner(nn.Module):
    """Region-set captioner. ``forward`` predicts the next word at each input token.

    Region embedding: LN(W_f feature + W_c (2 * center - 1) + W_s (width, height)).
    W_c is the region analogue of the grid model's absolute position projection,
    on the same [-1, 1] coordinate scale. W_s gives each box its size.
    """

    def __init__(self, vocab_size, pad_id, config, options):
        super().__init__()
        if vocab_size <= 0 or not 0 <= pad_id < vocab_size:
            raise ValueError("vocab_size must be positive and pad_id must be in the vocabulary.")
        self.config, self.options = config, options
        self.vocab_size, self.pad_id = vocab_size, pad_id
        self.feature_projection = nn.Linear(config.feature_channels, config.d_model)
        self.center_position = nn.Linear(2, config.d_model, bias=False)
        self.size_position = nn.Linear(2, config.d_model, bias=False)
        self.image_norm = nn.LayerNorm(config.d_model)
        # Allocated in every arm so that arms share their initial weights. Unused modules get no gradient.
        self.visual_relation = RegionRelationBlock(config, options)
        self.token_embedding = nn.Embedding(vocab_size, config.d_model, padding_idx=pad_id)
        self.text_position = nn.Embedding(config.max_length, config.d_model)
        self.dropout = nn.Dropout(config.dropout)
        self.layers = nn.ModuleList([RegionDecoderLayer(config) for _ in range(config.n_layers)])
        self.final_norm = nn.LayerNorm(config.d_model)
        self.output_projection = nn.Linear(config.d_model, vocab_size)
        self.box_classifier = nn.Linear(config.d_model, options.num_classes)
        if config.embedding_init_std is not None:
            with torch.random.fork_rng(devices=[]), torch.no_grad():
                self.token_embedding.weight.normal_(mean=0.0, std=config.embedding_init_std)
                self.token_embedding.weight[pad_id].zero_()

    # Reuse the tested greedy and beam decoders. They call self(features, tokens) and
    # only need features.shape[0], features.device and features.repeat_interleave.
    generate = Captioner.generate
    generate_beam = Captioner.generate_beam

    def active_parameter_names(self):
        """Names of the parameters that the forward pass of this arm uses."""
        skip = []
        if not self.options.relation:
            skip.append("visual_relation.")
        elif not self.options.geometry:
            skip.append("visual_relation.geometry_weight.")
        if not self.options.classify:
            skip.append("box_classifier.")
        return [name for name, _ in self.named_parameters() if not any(name.startswith(s) for s in skip)]

    def encode(self, packed, return_attention=False):
        features, boxes, valid = unpack_regions(packed, self.config.feature_channels)
        if not valid[:, WHOLE_VIEW_INDEX].all():
            raise ValueError("Region 0 must be the valid whole-view region in every image.")
        centers = torch.stack(((boxes[..., 0] + boxes[..., 2]) - 1, (boxes[..., 1] + boxes[..., 3]) - 1), dim=-1)
        sizes = torch.stack((boxes[..., 2] - boxes[..., 0], boxes[..., 3] - boxes[..., 1]), dim=-1)
        regions = self.feature_projection(features) + self.center_position(centers) + self.size_position(sizes)
        regions = self.image_norm(regions) * valid.unsqueeze(-1)
        attention = None
        if self.options.relation:
            regions, attention = self.visual_relation(regions, boxes, valid, return_attention=True)
        return regions, valid, attention

    def classify_boxes(self, regions):
        return self.box_classifier(regions)

    def forward(self, packed, tokens, return_regions=False):
        if tokens.ndim != 2 or tokens.shape[0] != packed.shape[0]:
            raise ValueError("tokens must have shape [batch, length] and match the region batch.")
        if not 1 <= tokens.shape[1] <= self.config.max_length:
            raise ValueError("Token length must be between 1 and config.max_length.")
        regions, region_valid, _ = self.encode(packed)
        text_valid = tokens.ne(self.pad_id)
        positions = torch.arange(tokens.shape[1], device=tokens.device)
        hidden = self.token_embedding(tokens) * math.sqrt(self.config.d_model)
        hidden = self.dropout(hidden + self.text_position(positions)) * text_valid.unsqueeze(-1)
        for layer in self.layers:
            hidden, _ = layer(hidden, regions, text_valid, region_valid)
        logits = self.output_projection(self.final_norm(hidden)) * text_valid.unsqueeze(-1)
        return (logits, regions) if return_regions else logits


def grid_cell_boxes(height, width):
    """Boxes of the cells of a height x width grid, in the row-major order of ``flatten``."""
    ys = torch.arange(height, dtype=torch.float32)
    xs = torch.arange(width, dtype=torch.float32)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack((xx / width, yy / height, (xx + 1) / width, (yy + 1) / height), dim=-1).reshape(-1, 4)


__all__ = ["RegionOptions", "RegionCaptioner", "RegionRelationBlock", "box_relation_geometry",
           "sinusoid_geometry_embedding", "pack_regions", "unpack_regions", "grid_cell_boxes",
           "spatial_coordinates", "ModelConfig", "CaptionDecoderLayer", "WHOLE_VIEW_INDEX"]
