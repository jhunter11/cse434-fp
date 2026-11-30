# Region study: object boxes, box relations, and per-box classes

Status: design fixed on November 30, 2026, before any region-study score existed.
Results go in `results/region-study/` after the runs finish.
Every result uses the 200 confirmation images. The team has inspected those images before, so every result is exploratory.
The 1,000 test images stay sealed.

## Question

The midterm "relation" decoder relates fixed grid cells, not objects.
A cell has no object extent, so its geometry reduces to a fixed relative-position bias.
The Object Relation Transformer (ORT) relates detected object boxes instead (Herdade et al., NeurIPS 2019).
This study asks three questions on one frozen encoder:

1. Does a relation block help over the plain decoder? Does grid geometry help over content attention? These are the P/C/G comparisons from the Part 1 architecture review.
2. Do detected object boxes help compared with grid cells? Does ORT box geometry help compared with content attention over the same boxes?
3. Does a per-box classification loss help the captions?

## Pipeline

1. **View.** Each image goes through `Resize(256)` and `CenterCrop(224)`, the transform of the existing DINOv2 decoder.
2. **Encoder.** Frozen DINOv2-base (`facebook/dinov2-base`, revision `f9e44c81`) gives a 16 x 16 patch grid.
   An average pool to 8 x 8 gives the grid of the existing decoder.
   A check on 40 images found a maximum absolute difference of 0.0 against the November 13 local DINOv2 cache.
3. **Detector.** A frozen COCO-pretrained Faster R-CNN (torchvision `fasterrcnn_resnet50_fpn_v2`, `COCO_V1`) runs on the same region of the original full-resolution image.
   The script keeps up to 16 boxes with a score of 0.3 or more, in score order.
4. **Box features.** RoIAlign over the 16 x 16 patch grid gives one 768-value feature per box (2 x 2 bins, averaged).
   Region 0 is always the whole view.
5. **Decoder.** The decoder is trained from scratch. It is the same decoder as the existing one, with cross-attention over the regions.

`scripts/extract_regions.py` writes both caches with a provenance sidecar.
The sidecar holds the file hash, the dataset signature, the encoder and detector state hashes, and the settings.
The trainers refuse a cache whose hash or dataset signature does not match.

## Arms

| Arm | Visual tokens | Relation block | Per-box class loss |
|---|---|---|---|
| P | 8 x 8 grid | none (existing plain decoder) | no |
| C | 8 x 8 grid | content attention, geometry off | no |
| G | 8 x 8 grid | content attention plus the existing grid geometry bias | no |
| BC | boxes plus whole view | content attention, geometry off | no |
| BG | boxes plus whole view | content attention plus ORT box geometry | no |
| BGK | boxes plus whole view | as BG | yes, weight 0.5 |

P, C, and G use the existing `Captioner`. BC, BG, and BGK use `RegionCaptioner` (`src/captionbench/custom/regions.py`).
The box geometry follows the ORT release: `log(max(|dx| / w, 1e-3))`, `log(max(|dy| / h, 1e-3))`, `log(w_i / w_j)`, `log(h_i / h_j)`, a 64-value sinusoid embedding, and `log(max(ReLU(W_G e), 1e-6))` added to the attention logits.
The per-box head predicts the detector's class (80 COCO classes) from each box token. The detector class is a pseudo-label, not a human annotation.

All arms allocate the same relation and classifier weights. The same seed therefore gives the same initial weights for every shared parameter.
Each run reports allocated and active parameter counts.

## Fixed settings

The settings below are the same for every arm. They repeat the November 13 DINOv2 recipe, except that every arm uses one learning rate.
The older command-line default gave relation runs a different learning rate.

- Width 256, 2 layers, 4 heads, feed-forward 512, dropout 0.3.
- AdamW: learning rate 9e-4, weight decay 0.05, gradient clip 1.0, batch 128, 30 epochs.
- Seeds 17, 29, 43. Vocabulary from training captions, minimum count 2.
- Fit on train6000. Select the epoch with the lowest caption token loss on search800. The per-box loss does not enter selection.
- Caption confirmation200 with greedy decoding and with three-beam decoding (length penalty 1.0), from the same weights.
- Score every arm in one process with the same scorer: corpus BLEU-4, METEOR, CIDEr-D, and CLIPScore.
  Score each arm on its own images and on the five fixed cyclic shifts.

## Planned contrasts

These contrasts are fixed now. Greedy decoding is the primary decoder for mechanism contrasts, because beam search adds a search effect. Beam results are also reported.

| Contrast | Meaning |
|---|---|
| C - P | Content relation block over grid cells |
| G - C | Grid geometry bias (Part 1 primary) |
| BC - C | Boxes instead of grid cells, both content-only |
| BG - BC | ORT box geometry (box-study primary) |
| BGK - BG | Per-box classification loss |
| BG - G | Box geometry model versus grid geometry model |

Metrics for contrasts are the per-image METEOR, CIDEr-D, CLIPScore, and sentence BLEU-4 values.
For each image, average each arm over its three seeds. Then resample the images 2,000 times, with the same images for both arms.
The 95% percentile interval conditions on these three seeds. The tables also report per-seed differences and the seed spread.
The contrasts get no multiplicity correction, because the study is exploratory. An interval that contains zero is inconclusive.

## Claim limits

- Automatic metrics do not measure binding accuracy. A binding claim needs the human-checked probe set from the Part 1 review, which does not exist yet.
- Frozen DINOv2 and the COCO detector carry outside pretraining. Their overlap with Flickr8k images is unknown. COCO and Flickr8k both come from Flickr.
- Per-box accuracy is agreement with the detector, not correctness against people.
- Local runs use one RTX 5070 with PyTorch `2.12.0.dev20260407+cu128` and NLTK 3.10.4. The November 13 cloud runs used other versions.
  Do not mix these runs with the cloud scores in one controlled comparison.

Wording for a positive contrast: "On the exploratory confirmation sample, under the declared encoder, detector, budget, and scorer, <arm A> had higher <metric> than <arm B> (difference, 95% CI). This result does not establish better human-rated grounding."
Wording for a null contrast: "<mechanism> produced no reliable change in <metric> under the declared setting."

## Reproduce

```powershell
uv sync --locked --extra dev --extra models
python scripts/extract_regions.py --manifest data/flickr8k.jsonl --output-dir outputs/region-study/cache
python scripts/run_region_study.py --work outputs/region-study --cache-dir outputs/region-study/cache --parallel 3 --baselines outputs/study-improve/val-blip-base.jsonl outputs/study-improve/val-blip-large.jsonl
```

`scripts/draw_regions.py` draws the boxes on the encoder view for a visual check. Its output contains Flickr photos, so keep it out of public folders.
`tests/test_custom_regions.py` checks three things:

- The box geometry matches a line-by-line port of the ORT release.
- The encoder-view crop matches torchvision.
- The region decoder reproduces the existing grid decoder exactly when it receives the same grid.
