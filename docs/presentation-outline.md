# Final presentation outline (eight minutes)

Every number below comes from `results/region-study/`, `results/metric-panel/`, and `results/midterm/`.
Every result uses validation images that the team has seen. Say "exploratory" once at the start and once at the end.
Scope: `docs/final-scope.md`. Details: `docs/metric-study.md` and `docs/region-study.md`.

## Slide 1. The question (0:30)

- How much of the score of a caption does a model earn without its own image?
- Which caption metrics can tell a grounded caption from an ungrounded one?
- Does a decoder that relates detected objects, instead of grid cells, write better captions?

## Slide 2. The grounding gap (0:45)

- Score each caption on its own image. Then score it on five other images, with their references.
- The blind share is the score on other images divided by the score on the own image.
- Result, the same order for every system: CIDEr-D keeps about 7% on the wrong image, METEOR about 42%, CLIPScore about 60%.
- Caveat on the slide: the blind share follows the zero point of each metric. It compares systems on one metric. It does not rank metrics. Slide 3 ranks the metrics.

## Slide 3. The metric panel (1:30)

Seven metrics, three pairwise tests. A value is the share of pairs where the metric prefers the grounded side. 0.5 means that the metric is blind to the change.

| Metric | Own image | Object swap | Role swap |
|---|---|---|---|
| BLEU-4 | 0.889 | 0.722 | 0.769 |
| METEOR | 0.899 | 0.722 | 0.784 |
| CIDEr-D | 0.937 | 0.718 | 0.847 |
| CLIPScore | 0.973 | 0.812 | 0.693 |
| BERTScore F1 | 0.923 | 0.753 | 0.920 |
| Sentence embedding | 0.970 | 0.814 | 0.744 |
| NLI entailment | 0.897 | 0.766 | 0.834 |

- Own image: the caption on its own image against the same caption on a donor image (18 decoder runs, 200 images).
- Object swap: the caption before and after a decoder sees a swapped object (probe N1).
- Role swap: a reference sentence against the same sentence with its two actors swapped. Example: "a man chases a dog" becomes "a dog chases a man". 199 pairs from 94 images.
- Message 1: no metric wins all three tests.
- Message 2: CLIPScore and the sentence embedding pool each sentence into one vector. They are best at the own image and the object swap. They are worst at the role swap. BERTScore keeps one vector for each word and gets 0.92 on the role swap. Its interval [0.872, 0.956] does not overlap the CLIPScore interval [0.612, 0.770].
- Message 3: attention inside an encoder does not keep word order by itself. Word order survives when the comparison keeps word positions.
- Prior work on the slide: PASCAL-50S HI pairs, FOIL, ARO. Our tests are changed-target versions of these.

## Slide 4. The region study design (0:45)

- Frozen DINOv2-base. A COCO Faster R-CNN gives up to 16 boxes per image (median 4). RoIAlign gives one feature per box.
- Six arms, one recipe, three seeds: P (plain grid), C (grid relations), G (grid geometry), BC (boxes), BG (boxes and ORT geometry), BGK (BG and a per-box class loss).
- Contrasts fixed before any score existed.
- Four control arms, each fixed before its training (commits `8112ca1`, `ce28c20`): GR (64 grid cells through the region model), GB (cells plus boxes), GR4 and GR16 (4 or 16 uniform tiles).
- Picture: the box overlay sheet (`outputs/region-smoke/boxes.png`). It shows Flickr photos, so use it in class only. Do not post it.

## Slide 5. Scores (1:00)

- Table of greedy CIDEr-D, METEOR, and CLIPScore for the six arms and both BLIP models.
- Boxes score below grid cells: BC - C CIDEr-D -0.084 [-0.127, -0.041]. Every seed and every metric agree.
- ORT box geometry: no reliable change (BG - BC). Per-box class loss: no reliable change (BGK - BG).
- Grid geometry: no reliable change under greedy decoding. Beam search shows +0.039 CIDEr-D.
- Say: 48 planned intervals, no multiplicity correction.
- BLIP rows are reference points. Our decoders learned the Flickr8k caption style.

## Slide 6. Why do boxes score lower? (1:00)

- GB (boxes plus the 64 grid cells) against BG: +0.074 CIDEr-D [+0.029, +0.118]. The deficit was 0.080. Grid cells added back recover nearly all of it.
- GB against GR (cells alone): no reliable change. Detected boxes add nothing measurable on top of the cells.
- GR (cells through the region model) against G: a small cost, at most 0.035 CIDEr-D, mostly from one seed.
- Tile count: the same region model with 4, 16, and 64 uniform tiles scores 0.607, 0.649, and 0.684 greedy CIDEr-D. GR4 - GR: -0.077 [-0.130, -0.027], every seed and metric agree.
- The box arm (median 4 boxes, at most 16) scores 0.639, between 4 and 16 tiles. Under beam search it beats 4 tiles.
- Message: the box deficit is mostly a token-count effect. Object boxes are not worse than fixed tiles of a similar count. They add nothing on top of the dense grid.
- Chart: CIDEr-D against the number of visual tokens (4, 16, 64 tiles), with BG marked at its box count.
- Hybrid OC: the detector chooses where the fine cells go, and the background becomes 4 tokens. OC scores 0.682 with 43 tokens, GR 0.684 with 65. No reliable change, but the interval allows a loss of up to 0.043, so the planned 0.04 bound was missed. Add OC to the chart.

## Slide 7. Do the models use what the metrics miss? (1:00)

- N2: give the geometry term the wrong boxes. 18% of BG captions and 23% of BGK captions change. No metric changes. Controls without a geometry term change 0%.
- N1: swap the content of the top box with an object of another class. Grid arms adopt the donor word in about 64% of captions, box arms in about 39%. This is the opposite of the prediction.
- The control arms explain N1. With 4 uniform tiles, the model adopts the donor word in 39% of captions, as the box arms do. The whole-view token is not the cause, because GR responds like G.
- GB (boxes plus cells) takes its object words from the cells. A box-only edit changes the object word in 3% of captions, and a cell-only edit in 55%.
- N3: the study arms name an object that neither the detector nor the references support in 4% to 7% of captions. The tile arms give 6.8% to 8.5%. References give 2%, BLIP large 17%. Those captions have a smaller CIDEr-D gap in all 62 caption files.

## Slide 8. What is new and what is not (0:30)

- New: one panel joins the grounding gap and three pairwise tests on the same metrics and systems.
- New: the blind share follows the zero point of each metric, so it cannot rank metrics.
- New: the control arms that locate the box deficit.
- A token saving, not a method claim: the hybrid OC matches the grid with a third fewer visual tokens. It is built from known parts (object-guided token reduction), and our code saves no compute.
- Copies, and we say so: the pairwise tests (PASCAL-50S HI, FOIL, ARO), ORT geometry, CHAIR-style counting, BLIP baselines.

## Slide 9. Limits (0:30)

- Every result is exploratory. One sealed test run waits for approval.
- Pairwise preference is not human judgment. No binding claim without human labels. The two-rater forms are ready (`docs/binding-probes.md`).
- The role-swap rule makes some odd sentences. They affect every metric.
- Cost: every run peaked at epoch 5 to 7 of 30. One RTX 5070.

## Backup slides

- The full contrast table (`results/region-study/region-study.md`).
- The metric panel by arm group (`results/metric-panel/metric-panel.md`).
- The N1 all-boxes variant and the N2 "all positions" scope (`results/region-study/probes.md`).
- The post hoc check (`results/region-study/posthoc.json`).
- Per-box classes: 78.6% agreement with the detector against a 51.6% majority baseline.
