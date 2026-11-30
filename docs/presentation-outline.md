# Final presentation outline (eight minutes)

Every number below comes from `results/region-study/` and `results/midterm/`.
Every result uses the 200 confirmation images, so say "exploratory" once at the start and once at the end.
Scope: `docs/final-scope.md`.

## Slide 1. The question (0:30)

- How much of the score of a caption does a model earn without its own image?
- Does a decoder that relates detected objects, instead of grid cells, change that share or the scores?

## Slide 2. The grounding gap (1:00)

- Score each caption on its own image. Then score it on five other images, with their references. The gap is the difference.
- The blind share is the score on other images divided by the score on the own image.
- Result, the same for every one of 14 systems: CIDEr-D keeps about 7% on the wrong image, METEOR about 42%, CLIPScore about 60%.
- Message: the metric you choose decides how much "grounding" you measure.
- Chart: one bar group per metric, blind share, grid arms, box arms, and BLIP.

## Slide 3. The region study design (1:00)

- Frozen DINOv2-base. A COCO Faster R-CNN gives up to 16 boxes per image. RoIAlign gives one feature per box.
- Six arms, one recipe, three seeds: P (plain grid), C (grid relations), G (grid geometry), BC (boxes), BG (boxes and ORT geometry), BGK (BG and a per-box class loss).
- Contrasts fixed before any score existed (`docs/region-study.md`).
- Picture: the box overlay sheet (`outputs/region-smoke/boxes.png`). It shows Flickr photos, so use it in class only. Do not post it.

## Slide 4. Scores (1:15)

- Table of greedy CIDEr-D, METEOR, and CLIPScore for the six arms and both BLIP models.
- Boxes score below grid cells: BC - C CIDEr-D -0.084 [-0.127, -0.041]. Every seed and every metric agree.
- ORT box geometry: no reliable change (BG - BC). Per-box class loss: no reliable change (BGK - BG).
- Grid geometry: no reliable change under greedy decoding. Beam search shows +0.039 CIDEr-D. Name the 48 intervals and the lack of multiplicity correction.
- BLIP rows are reference points. Our decoders learned the Flickr8k caption style.

## Slide 5. Does the model use geometry? (1:00)

- N2: give the geometry term the wrong boxes and keep everything else.
- 18% of BG captions and 23% of BGK captions change. For G with wrong cells, 7% change.
- No metric changes. The controls without a geometry term change 0%.
- Message: the model uses box geometry, but the metrics cannot see what it changes.

## Slide 6. Do object tokens bind object words? (1:00)

- N1: swap the evidence of the top box with an object of another class from a donor image.
- Prediction: box arms follow the swap more often. Result: the opposite. Grid arms adopt the donor word in about 64% of captions, box arms in about 39%.
- Two limits: the box arms keep a whole-view token that still shows the original, and one swapped box covers about a third of the grid.
- N3: region arms name an unsupported object in 4% to 7% of captions. The references give 2%, BLIP large 17%. In all 14 caption sets, those captions had a smaller CIDEr-D gap.

## Slide 7. What is new and what is not (0:45)

- Partial addition: the grounding gap for reference-based metrics (first literature pass found related image-swap controls, but not this one).
- Controlled question: the six-arm comparison.
- Copies, and we say so: ORT geometry, CHAIR-style counting, BLIP baselines.
- Weak combination: detector boxes pooled from frozen DINOv2 patches.

## Slide 8. Limits and next steps (1:00)

- Every result is exploratory (confirmation images). One sealed test run waits for approval.
- No binding claim without human labels. The two-rater forms are ready (`docs/binding-probes.md`).
- Why boxes score lower is open. Two simple reasons do not explain it (box count, scene words).
- Cost: 18 runs in 31 minutes on one RTX 5070. Every run peaked at epoch 5 to 7 of 30.

## Backup slides

- The full contrast table (`results/region-study/region-study.md`).
- The N1 all-boxes variant and the N2 "all positions" scope (`results/region-study/probes.md`).
- The post hoc check (`results/region-study/posthoc.json`).
- Per-box classes: 78.6% agreement with the detector against a 51.6% majority baseline.
