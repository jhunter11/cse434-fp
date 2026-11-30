# Region study: object boxes, box relations, and per-box classes

Status: design fixed on November 30, 2026, before any region-study score existed. Runs and results finished the same day.
Results are in `results/region-study/` and in the "Results" section below.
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

## Control arms (added November 30, after the first results)

The first results showed that boxes score below grid cells. We added two control arms to explain that result. This design and its predictions were written before the control arms were trained.

| Arm | Visual tokens | Model |
|---|---|---|
| GR | whole view + 64 grid cells, each cell with its own box | `RegionCaptioner`, ORT geometry over the cell boxes |
| GB | whole view + detected boxes + 64 grid cells | `RegionCaptioner`, ORT geometry over all regions |

Grid cells and box regions are both means of DINOv2 patch tokens, so they share one feature space. Both arms use the fixed settings above, the same seeds, and no per-box loss.

| Contrast | Question | Prediction |
|---|---|---|
| GR - G | Does the region model or its geometry form cause the box deficit? | No reliable change. Then the deficit comes from the tokens, not from the code path |
| GB - GR | Do detected boxes add anything to the grid cells? | No reliable change |
| GB - BG | Do grid cells recover the box deficit? | GB scores higher than BG, by about the size of the box deficit |

These contrasts are post hoc in purpose, because the first results motivated them. They use the same scorer, decoders, and interval method as the planned contrasts.

## Tile-count controls (added November 30, after the GR and GB results)

The GR and GB results show that the box deficit follows the 64 grid cells. They do not show why. A box arm sees a median of 4 detected boxes per image (mean 6.2). So the cause can be the number of visual tokens, or the choice of regions. We added two arms to separate these two causes. This design and its predictions were written before the two arms were trained.

| Arm | Visual tokens | Model |
|---|---|---|
| GR4 | whole view + 4 tiles. Each tile is the mean of one 4 x 4 block of the 8 x 8 grid | `RegionCaptioner`, ORT geometry over the tile boxes |
| GR16 | whole view + 16 tiles. Each tile is the mean of one 2 x 2 block of the 8 x 8 grid | `RegionCaptioner`, ORT geometry over the tile boxes |

Both arms use the fixed settings, the same seeds, and no per-box loss, as GR does.

| Contrast | Question | Prediction |
|---|---|---|
| GR4 - BG | Do detected boxes beat 4 fixed tiles, at the median box count? | No reliable change |
| GR4 - GR | Does a cut from 64 cells to 4 tiles cause a deficit? | GR4 scores lower |
| GR16 - GR | Does a cut from 64 cells to 16 tiles cause a deficit? | No reliable change |

How we read the results:

- GR4 lower than GR and close to BG: the box deficit comes from too few tokens. Then detected boxes carry no more caption information than 4 fixed tiles.
- GR4 close to GR and higher than BG: the token count does not explain the deficit. Then the cause is in the detected boxes. Examples are their overlap, or the parts of the image that they leave out.
- Other outcomes leave the cause open.

These three contrasts add 24 intervals (3 contrasts, 4 metrics, 2 decoders).

## Hybrid arm OC (added November 30, after the background check)

The control arms show that more grid cells give better captions. They also show that the box features add nothing on top of the cells. The background check ("Where fine detail matters") shows that an average of the cells outside the boxes costs nothing measurable. The hybrid arm OC uses the detector to choose where the fine cells go, not as a feature. This design and its predictions were written before OC was trained.

OC gets these tokens (`object_cell_regions` in `src/captionbench/custom/region_data.py`):

- the whole-view token
- every 8 x 8 grid cell whose center lies inside a detected box, with its cell box
- every cell inside the box that joins the two top boxes, which holds a possible interaction
- one background token for each quarter of the image that has cells left. It is their mean, with the quarter as its box

On the confirmation images, OC has 43 tokens per image on average (median 46, range 5 to 65). GR has 65. OC uses `RegionCaptioner` with ORT geometry, the fixed settings, the same seeds, and no per-box loss.

| Contrast | Question | Prediction |
|---|---|---|
| OC - GR | Do the cells outside the boxes need full detail? | No reliable change |
| OC - GR16 | At a similar small budget, do detector-chosen cells beat uniform tiles? | OC scores higher |
| OC - BG | Do the grid cells under the boxes beat the box features? | OC scores higher |

Claim rule: the lower end of the greedy CIDEr-D interval for OC - GR decides the claim. If it is above -0.04, the claim is "a third fewer visual tokens (43 against 65), at most 0.04 CIDEr-D lower". If it is not, we report the loss. A detector still has to run, so this is a saving in visual tokens, not in total compute.

These three contrasts add 24 intervals. N1, N2, and N3 also run for OC.

## Probes after training (N1, N2, N3)

These probes come from the audit plan (`docs/audit-plan.md`, section 3). They change inputs, not weights. Their code was committed before the full results existed (commit `7e53570`).

**N1, object swap** (`scripts/region_probes.py`). The target is the top-scoring detected box of each image. A donor image with another top-box class gives its top-box content. A box arm gets the donor feature in the target region. A grid arm gets the donor content, resampled with RoIAlign, in the cells whose centers lie inside the target box. Each arm captions the edited input with greedy decoding. The script counts three things:

- how often the caption changes;
- how often the target class word drops out;
- how often the donor class word appears.

Two variants run. `swap1` changes only the top box, as the audit plan declares, and it is primary. `swap` changes every box of that class, and it is secondary. We wrote `swap` first and ran it on seed 17 before we added `swap1`.

Two limits apply to the N1 comparison:

- A box arm keeps its whole-view region, which still shows the original object.
- One grid box covers many cells. On seed 17, `swap1` replaced 22.5 of 64 cells on average.

So N1 compares two kinds of edit, not two equal amounts of evidence.

**N2, geometry permutation.** Only images with two or more object boxes take part. Scope `relation` gives the geometry term wrong positions and keeps everything else. For BG and BGK, the boxes move among the object regions. For G, the cells of the grid bias move. P, C, and BC have no geometry term, so their captions must not change. The script stops if they change. Scope `all` permutes every position input.

**N3, unsupported object words** (`scripts/hallucination_proxy.py`). This is a CHAIR-style count (Rohrbach et al., 2018). A caption class is unsupported when neither the detector nor any reference names it. Each human reference, scored against the other four references and the detector, gives the noise floor of this proxy. The script also compares the per-image grounding gap of captions with and without an unsupported class.

**N1 and N2 on the control arms (added November 30, after the control-arm scores).** The control arms get the same feature edits through their own tokens. For N1, the edited 8 x 8 grid of the grid arms goes through `cell_regions`. GB also gets the edited box of the box arms. GB has two more variants: `swap1-box` edits only its box token, and `swap1-cells` edits only its grid cells. For N2, scope "relation" gives the geometry term the positions of other regions, for every region except the whole view. These predictions were written before the run:

| Contrast or variant | Question | Prediction |
|---|---|---|
| N1: GR - G | Does the whole-view token hold back the swap? GR has it, G does not | GR adopts the donor word less often |
| N1: GB - BG | Do grid cells carry the swap into a box model? | GB adopts the donor word more often |
| N1: GB, `swap1-cells` and `swap1-box` | Which tokens does GB read for the object word? | The cell edit moves GB about as much as the full edit. The box edit moves it little |
| N1: GR4 - GR, GR16 - GR | Do coarse tiles dilute the swap? | Fewer tiles adopt the donor word less often |
| N2 relation: GR, GB, GR4, GR16 | Do the control arms use their geometry term? | They change fewer captions than BG. No metric changes reliably |

## Results (November 30, 2026)

All numbers come from the 200 confirmation images and three seeds. Every result is exploratory.
Files: `results/region-study/region-study.md` (scores and contrasts), `probes.md` (N1, N2), `hallucination-proxy.json` (N3), `posthoc.json`, and `training.json`.

### Scores (greedy decoding, mean ± seed SD)

| System | CIDEr-D | METEOR | CLIPScore | BLEU-4 (corpus) |
|---|---|---|---|---|
| P | 0.718 ± 0.011 | 0.435 ± 0.006 | 0.739 ± 0.004 | 0.272 ± 0.017 |
| C | 0.720 ± 0.026 | 0.427 ± 0.010 | 0.731 ± 0.005 | 0.275 ± 0.012 |
| G | 0.719 ± 0.036 | 0.430 ± 0.002 | 0.736 ± 0.009 | 0.275 ± 0.009 |
| BC | 0.637 ± 0.006 | 0.415 ± 0.013 | 0.712 ± 0.008 | 0.243 ± 0.005 |
| BG | 0.639 ± 0.036 | 0.417 ± 0.011 | 0.719 ± 0.007 | 0.250 ± 0.016 |
| BGK | 0.648 ± 0.015 | 0.412 ± 0.002 | 0.713 ± 0.006 | 0.243 ± 0.004 |
| GR (control) | 0.684 ± 0.030 | 0.427 ± 0.003 | 0.731 ± 0.005 | 0.261 ± 0.009 |
| GB (control) | 0.712 ± 0.017 | 0.436 ± 0.003 | 0.731 ± 0.006 | 0.275 ± 0.008 |
| GR4 (control) | 0.607 ± 0.023 | 0.412 ± 0.008 | 0.711 ± 0.010 | 0.233 ± 0.019 |
| GR16 (control) | 0.649 ± 0.013 | 0.418 ± 0.004 | 0.722 ± 0.004 | 0.246 ± 0.008 |
| OC (hybrid) | 0.682 ± 0.029 | 0.430 ± 0.009 | 0.733 ± 0.007 | 0.265 ± 0.016 |
| BLIP base (released) | 0.551 | 0.358 | 0.720 | 0.229 |
| BLIP large (released) | 0.703 | 0.467 | 0.756 | 0.205 |

Our decoders learned the Flickr8k caption style, and the released BLIP models did not. So the BLIP rows are reference points, not a fair competition.

### Planned contrasts (greedy, image bootstrap, 95% interval)

| Contrast | Result |
|---|---|
| C - P | No reliable change in CIDEr-D, METEOR, or BLEU. CLIPScore -0.008 [-0.013, -0.003] |
| G - C (Part 1 primary) | No reliable change under greedy decoding. Under beam search: CIDEr-D +0.039 [+0.010, +0.065] |
| BC - C | Boxes score lower on all four metrics. CIDEr-D -0.084 [-0.127, -0.041]. All three seeds agree |
| BG - BC (box-study primary) | No reliable change in CIDEr-D or METEOR. CLIPScore +0.007 [+0.002, +0.012] |
| BGK - BG | No reliable change |
| BG - G | The box model scores lower. CIDEr-D -0.080 [-0.130, -0.032] |

The study reports 48 intervals (6 contrasts, 4 metrics, 2 decoders) with no multiplicity correction. About two or three of them can exclude zero by chance. An interval that only just excludes zero is weak evidence. The one consistent result is that boxes score below grid cells. It holds for every metric, every seed, and both decoders.

Wording under the claim rules: "On the exploratory confirmation sample, under the declared encoder, detector, budget, and scorer, the grid arms had higher CIDEr-D than the box arms (BC - C: -0.084, 95% CI [-0.127, -0.041]). ORT box geometry produced no reliable change in CIDEr-D or METEOR. This result does not establish anything about human-rated grounding."

### Grounding gap

| System | CIDEr-D blind share | METEOR blind share | CLIPScore blind share |
|---|---|---|---|
| Grid arms (P, C, G) | 0.07 | 0.40 to 0.42 | 0.59 to 0.60 |
| Box arms (BC, BG, BGK) | 0.08 | 0.42 to 0.44 | 0.61 to 0.62 |
| Cell arms (GR, GB) | 0.07 | 0.41 | 0.60 to 0.61 |
| Tile arms (GR16, GR4) | 0.08, 0.09 | 0.43, 0.45 | 0.61, 0.62 |
| Hybrid arm (OC) | 0.08 | 0.42 | 0.60 to 0.61 |
| BLIP base, BLIP large | 0.07 to 0.08 | 0.41 to 0.42 | 0.60 to 0.65 |

The blind share is the score on other images divided by the score on the own image. CLIPScore keeps about 60% of its value on the wrong image. CIDEr-D keeps about 7%. The order is the same for every system.
The blind share depends on the zero point of each metric, so this order does not rank the metrics by grounding. For example, CLIPScore prefers the own image more often than CIDEr-D does. `docs/metric-study.md` compares the metrics with pairwise tests.

### Probes

- **N1, object swap (primary variant, top box).** Grid arms dropped the target word in 57% to 59% of captions and adopted the donor word in 63% to 65%. Box arms dropped it in 34% to 37% and adopted the donor word in 39% to 40%. Box minus grid: dropped -0.229 [-0.291, -0.173], adopted -0.252 [-0.310, -0.200]. This is the opposite of the prediction. The two limits in the N1 description apply: the box arms keep the whole-view region, and one grid box covers 22.5 of 64 cells on average.
- **N2, geometry permutation (scope "relation").** Wrong boxes in the geometry term changed 18% of BG captions and 23% of BGK captions. Wrong cells changed 7% of G captions. No metric changed reliably for any arm. The controls (C, BC) did not change at all. So the trained models use box geometry, but the four metrics do not register that use.
- **N3, unsupported objects.** The six study arms, GR, GB, and OC named an unsupported object in 4% to 7% of captions. The tile arms GR4 and GR16 gave 6.8% to 8.5%. The human references give 2%, BLIP base 6%, and BLIP large 17%. In all 24 caption sets (68 caption files), the captions with an unsupported object had a smaller CIDEr-D grounding gap.
- **Per-box classes (BGK).** The head agreed with the detector on 78.6% of 1,278 confirmation boxes. Always predicting "person" gives 51.6%. The per-box loss did not change caption scores.

### Probes of the control arms

The predictions are in "N1 and N2 on the control arms" above. They were committed before the run (commit `76b9e05`). The rerun gave the six study arms the same counts and scores as before. Only their CLIPScore changes moved, by less than 0.0000001, because CLIP embedded the captions in other batches.

| Contrast or variant | Prediction | Result | Prediction held |
|---|---|---|---|
| N1: GR - G | GR adopts the donor word less often | No reliable change. Adopted -0.015 [-0.040, +0.011] | No |
| N1: GB - BG | GB adopts the donor word more often | Adopted +0.206 [+0.148, +0.262] | Yes |
| N1: GB variants | The cell edit moves GB about as much as the full edit. The box edit moves it little | Full edit: 59% adopted. Cell edit: 55%. Box edit: 3% adopted, and the target word drops from 0.2% of captions | Yes |
| N1: GR4 - GR, GR16 - GR | Fewer tiles adopt the donor word less often | GR4: -0.238 [-0.294, -0.184]. GR16: -0.046 [-0.080, -0.013] | Yes |
| N2 relation: control arms | Fewer changed captions than BG (18%). No metric changes reliably | GR 13%, GR16 6%, GR4 2%. GB 26%, more than BG (+0.076 [+0.026, +0.124]). GB CIDEr-D -0.017 [-0.035, -0.001]. Four more intervals exclude zero, all smaller than 0.003 | Partly. GB changes more captions, and its CIDEr-D falls a little |

The swap response follows the token count, as the scores do (N1, top box, donor word adopted):

| Arm | Visual tokens | Donor word adopted |
|---|---|---|
| GR4 | whole view + 4 tiles | 0.390 |
| BC, BG, BGK | whole view + detected boxes (median 4) | 0.386 to 0.400 |
| GR16 | whole view + 16 tiles | 0.582 |
| GR | whole view + 64 cells | 0.626 |
| G | 64 cells, grid model | 0.637 |

What this shows:

- The whole-view token does not explain the weak swap response of the box arms. GR has a whole-view token, and it responds like G. This removes the first N1 limit.
- The box arms follow an object swap about as often as 4 tiles do. More tokens give a stronger response.
- GB takes its object words from the grid cells. An edit of its box token alone changes 44% of its captions, but it almost never changes the object word. So the boxes add nothing on top of the cells because the model does not read them for objects.
- GB is the only arm whose score falls when its positions are permuted. CIDEr-D falls by 0.017 under scope "relation" and by 0.032 under scope "all".

### Post hoc check (written after the results)

We checked two simple reasons for the box deficit. Neither holds:

- The deficit appears for images with 0 to 2, 3 to 6, and 7 to 16 boxes.
- Box and grid arms name the scene words of the references (grass, water, snow, street) equally often, at 0.50 to 0.52.

After this check, two candidates remained. A box arm sees fewer and coarser tokens than 64 grid cells. The box arms also had a higher token loss on the selection images (2.72 against 2.67). The control arms below test the first candidate.

### Control arms GR and GB

The design and predictions are in "Control arms" above. They were committed before training (commit `8112ca1`).

| Contrast | Prediction | Result | Prediction held |
|---|---|---|---|
| GB - BG | GB scores higher, by about the size of the box deficit | GB scores higher on all four metrics under greedy decoding, and all three seeds agree. CIDEr-D +0.074 [+0.029, +0.118]. The box deficit (BG - G) was -0.080 | Yes |
| GB - GR | No reliable change | No reliable change under greedy decoding. One beam interval just excludes zero: CLIPScore +0.0054 [+0.0002, +0.0108] | Yes |
| GR - G | No reliable change | GR scores a little lower. Greedy CIDEr-D -0.035 [-0.069, -0.002], but one seed gives -0.110 and the other two give +0.008 and -0.002. Beam METEOR -0.011 [-0.022, -0.002] and beam CLIPScore -0.007 [-0.012, -0.002] | Partly. 3 of 8 intervals exclude zero, all of them negative |

The token loss on the selection images agrees. GR gives 2.676 to 2.681 and GB gives 2.678 to 2.687. The grid arms give 2.664 to 2.687, and the box arms give 2.720 to 2.737.

The control contrasts add 24 intervals, so about one of them can exclude zero by chance. What this shows:

- The box deficit comes mostly from the loss of the 64 grid cells. Grid cells added back to the boxes recover nearly all of it.
- Detected boxes add no measurable gain on top of the grid cells.
- The region model with cell boxes costs a little against the grid model (GR - G). The cost is at most 0.035 in CIDEr-D, less than half of the box deficit. One seed gives most of it.

Wording under the claim rules: "On the exploratory confirmation sample, under the declared encoder, detector, budget, and scorer, grid cells added to the detected boxes raised CIDEr-D (GB - BG: +0.074, 95% CI [+0.029, +0.118]). Detected boxes added to the grid cells produced no reliable change. This result does not establish anything about human-rated grounding."

### Tile-count controls GR4 and GR16

The design and predictions are in "Tile-count controls" above. They were committed before training (commit `ce28c20`).

| Contrast | Prediction | Result | Prediction held |
|---|---|---|---|
| GR4 - GR | GR4 scores lower | GR4 scores lower on all four metrics under both decoders, and all three seeds agree. Greedy CIDEr-D -0.077 [-0.130, -0.027] | Yes |
| GR4 - BG | No reliable change | Greedy: no reliable change in CIDEr-D, METEOR, or BLEU, and CLIPScore -0.008 [-0.015, -0.001]. Beam: GR4 scores lower on all four metrics, CIDEr-D -0.058 [-0.102, -0.017] | Under greedy decoding, mostly. Under beam search, no: the boxes beat 4 tiles |
| GR16 - GR | No reliable change | GR16 scores lower. Greedy: CLIPScore -0.009 [-0.015, -0.003], and the other three intervals contain zero. Beam: CIDEr-D -0.048 [-0.090, -0.010], and the METEOR and BLEU intervals also exclude zero. Every seed gives a lower CIDEr-D | No. 16 tiles also cost |

The scores rise with the number of tiles, and the token loss falls in the same order:

| Arm | Visual tokens | CIDEr-D, greedy | CIDEr-D, beam | Token loss on the selection images |
|---|---|---|---|---|
| GR4 | whole view + 4 tiles | 0.607 | 0.623 | 2.738 to 2.744 |
| BG | whole view + detected boxes (median 4, mean 6.2, at most 16) | 0.639 | 0.681 | 2.720 to 2.730 |
| GR16 | whole view + 16 tiles | 0.649 | 0.685 | 2.706 to 2.716 |
| GR | whole view + 64 cells | 0.684 | 0.733 | 2.676 to 2.681 |

The tile contrasts add 24 intervals. The study now reports 96 intervals in all. What this shows:

- Under the fixed recipe, the caption scores rise with the number of visual tokens: 4 tiles, then 16, then 64.
- The box arm BG scores between 4 and 16 tiles, close to 16 tiles. This comparison was not planned, so it has no interval.
- So the box deficit is mostly an effect of the token count. Detected boxes are not worse than fixed tiles of a similar count. Under beam search, they beat 4 tiles.
- Fewer tokens also give a larger blind share on every metric (see "Grounding gap"). They also give more unsupported object words (see N3).

Wording under the claim rules: "On the exploratory confirmation sample, under the declared encoder, detector, budget, and scorer, captions scored higher with more grid tiles (GR4 - GR CIDEr-D: -0.077, 95% CI [-0.130, -0.027]). The box arm scored between the 4-tile and 16-tile arms. This result does not establish anything about human-rated grounding."

### Where fine detail matters (post hoc, no training)

This check (`scripts/object_cell_check.py`, `results/region-study/object-cell-check.json`) asks where fine detail matters, with no training. The detected boxes cover a median of 38 of the 64 cells. In the trained G and GR runs, we replaced a set of cells with their mean, in each quadrant of the image:

- Background cells (outside every box) averaged: no reliable change. GR CIDEr-D +0.001 [-0.019, +0.021], G -0.015 [-0.045, +0.013].
- Object cells (inside the boxes) averaged: GR CIDEr-D -0.069 [-0.113, -0.029], G -0.069 [-0.111, -0.028].

The object edit touches more cells (36 against 28 on average). Both edits give the models inputs that they did not see in training. So this check shows that background detail costs nothing measurable here. It does not measure how much object detail is worth.

### Hybrid arm OC

The design, predictions, and claim rule are in "Hybrid arm OC" above. They were committed before training (commit `6eb8bb0`).

| Arm | Visual tokens per image | CIDEr-D, greedy | METEOR | CLIPScore | CIDEr-D, beam |
|---|---|---|---|---|---|
| GR16 | 17 | 0.649 | 0.418 | 0.722 | 0.685 |
| BG | 7.4 on average | 0.639 | 0.417 | 0.719 | 0.681 |
| OC | 43 on average | 0.682 | 0.430 | 0.733 | 0.703 |
| GR | 65 | 0.684 | 0.427 | 0.731 | 0.733 |

| Contrast | Prediction | Result | Prediction held |
|---|---|---|---|
| OC - GR | No reliable change | No reliable change on all four metrics under greedy decoding. CIDEr-D -0.002 [-0.043, +0.035]. Beam: CIDEr-D -0.030 [-0.069, +0.010], and CLIPScore favors OC, +0.007 [+0.001, +0.012] | Yes |
| OC - GR16 | OC scores higher | CLIPScore +0.010 [+0.004, +0.016] (beam +0.008 [+0.003, +0.013]). CIDEr-D +0.033 [-0.015, +0.081], and the METEOR and BLEU intervals touch zero | Partly. Only CLIPScore is reliable |
| OC - BG | OC scores higher | METEOR +0.013 [+0.001, +0.026] and CLIPScore +0.014 [+0.007, +0.020]. CIDEr-D +0.043 [-0.000, +0.086]. Beam: only CLIPScore is reliable | Mostly. Every point estimate is positive |

**Claim rule.** The lower end of the greedy OC - GR CIDEr-D interval is -0.043. That is below -0.04, so the planned claim does not hold. What we report: OC used a third fewer visual tokens (43 against 65) with no reliable change from GR. The interval does not rule out a loss of up to 0.043 CIDEr-D.

Other measures of OC:

- Token loss on the selection images: 2.682 to 2.688, at the level of GR (2.676 to 2.681).
- Blind share: CIDEr-D 0.08, METEOR 0.42, CLIPScore 0.60 to 0.61, like the grid arms.
- N1: OC adopts the donor word in 62% of captions, like GR (63%) and far more than BG (39%). OC - BG: +0.229 [+0.168, +0.287].
- N2, scope "relation": OC changes 30% of its captions, more than any other arm. No metric changes reliably.
- N3: OC names an unsupported object in 5.5% to 5.8% of captions.

**Compute.** OC saves visual tokens, not compute, in this code. Every image is padded to 69 slots (1 + 64 + 4), so the decoder does the same work as GR. An OC run trained in about 570 seconds with three runs at once. A GR run trained in 300 to 340 seconds with two at once. The detector also has to run. The saving matters only where each visual token has a cost, for example as input to a language model, and only with code that does not pad.

The hybrid contrasts add 24 intervals. The study now reports 120 intervals in all.

### Cost

The 18 runs of the six study arms took 31.2 minutes on one RTX 5070 with three processes at once. The six GR and GB runs took 17.0 minutes with two processes. The six GR4 and GR16 runs took 9.3 minutes with three processes. The three OC runs took 10.1 minutes with three processes. Every run selected epoch 5, 6, or 7 of 30.

## Claim limits

- Automatic metrics do not measure binding accuracy. A binding claim needs the human-checked probe set from the Part 1 review, which does not exist yet.
- Frozen DINOv2 and the COCO detector carry outside pretraining. Their overlap with Flickr8k images is unknown. COCO and Flickr8k both come from Flickr.
- Per-box accuracy is agreement with the detector, not correctness against people.
- The control arms test the token count with uniform tiles. They do not test boxes of other sizes or other detectors.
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

The second command trains the 18 runs, scores them, runs the analysis, and then runs N3, N1, and N2.
`scripts/draw_regions.py` draws the boxes on the encoder view for a visual check. Its output contains Flickr photos, so keep it out of public folders.
`tests/test_custom_regions.py` checks three things:

- The box geometry matches a line-by-line port of the ORT release.
- The encoder-view crop matches torchvision.
- The region decoder reproduces the existing grid decoder exactly when it receives the same grid.
