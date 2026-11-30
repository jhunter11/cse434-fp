# Sealed test run: the region study on the 1,000 test images

Status: protocol frozen on November 30, 2026, before any test feature, caption, or score existed.
The owner approved one sealed run of all arms on November 30, 2026 (decision 1 in `docs/final-scope.md`).
The "Results" section comes after the run. The protocol sections above it do not change after the freeze commit.

## Why this run exists

Every region-study result so far uses the 200 confirmation images. The team inspected those images before the study, so every result is exploratory.
This run scores the trained arms one time on the 1,000 test images of Flickr8k. No part of the project has used these images.
The run shows which confirmation findings hold on new images.

## What runs

- **Arms.** P, C, G, BC, BG, BGK, GR, GB, GR4, GR16 and OC. The arms are as `docs/region-study.md` defines them.
- **Seeds.** 17, 29 and 43. That gives 33 checkpoints, at `outputs/region-study/runs/region-<arm>-s<seed>/best.pt`.
  The table at the end gives the SHA-256 of each file. Each hash equals the `checkpoint_sha256` in the summary of its run.
- **No training and no tuning.** No checkpoint, setting, vocabulary, or decoder changes.
- **Decodes.** Greedy decoding and beam search with 3 beams. Both use length penalty 1.0 and at most 24 new tokens, as in the study. That gives 66 caption files.
- **Images.** All 1,000 images with split `test` in `data/flickr8k.jsonl` (SHA-256 `cbb67c8a9abd5096e47ae411ed4706f4c93aaba2edb03c49c6f345d07f0f4f70`).
  The sorted ID list is in `configs/partition/test-ids.json`.
  The SHA-256 of the sorted IDs joined by newlines (the `image_ids_sha256` rule of the scorer) is `dcb37c9f44f9c0877c1310abe53203e7f06f720af2db2bb53438697d69988548`.
  No test image is also a training, search, or confirmation image.
- **Features.** The study extractor, `scripts/extract_regions.py`, with the same settings as `outputs/region-study/cache/*.json`:
  - DINOv2-base at revision `f9e44c814b77203eaa57a6bdbbd535f21ede1415`, with `Resize(256)` and `CenterCrop(224)`;
  - torchvision Faster R-CNN ResNet-50 FPN v2 (COCO), score 0.3 or more, at most 16 boxes, batches of 4 images.
  - The run must give the same encoder state hash (`1a8089127a9ae60d66b69046b15bb0c0d937cae1a7f503e4b935c8875e7354fb`) and detector state hash (`a2765a5273d150a1d653a77336cb88345ea274565a0d57bfed17a9a76259844d`) as the study cache.
  - The test cache goes to `outputs/sealed-test/cache/`.
- **Software.** The Python that trained the runs and built the study cache: `C:\Python314\python.exe`, torch 2.12.0.dev20260407+cu128, torchvision 0.27.0.dev20260407+cu128, and transformers 5.5.0, on the RTX 5070.
- **Captions.** `outputs/sealed-test/test-region-<arm>[-beam]-s<seed>.jsonl`. Captions stay out of git.

## Checks before the test run

The pipeline changes only by parameters: the split, the image IDs, and the file names. Before any test image goes through it, the pipeline must reproduce the study on the 200 confirmation images:

1. **Extractor.** Build the train and validation cache again with the changed extractor, in a separate folder. For the 200 confirmation images, the grids, packed regions, box labels, and detections must be equal to those in `outputs/region-study/cache/`.
2. **Captions from the study cache.** Caption the 200 confirmation images from `outputs/region-study/cache/` with the new caption path. All 66 files must have the same caption for each image as `outputs/region-study/confirm-region-*.jsonl`.
3. **Captions from the new cache.** Do step 2 again from the cache of step 1. The same rule applies.
4. **Analysis.** Score the captions of step 3 with `scripts/grounding_gap.py` and analyze them with the changed analysis script. Use the same inputs as the study, including the two BLIP baseline files. The output must be byte-identical to `results/region-study/region-study.json`.

If a check fails, find the cause and fix the pipeline before any test image goes through it.
If step 1 shows only floating-point differences and steps 2 to 4 still pass, record this as a deviation and continue.

## Scoring

- **Scorer.** `scripts/grounding_gap.py --split test` over the 1,000 sorted IDs. Captions get scores on their own image (matched) and on donor images (mismatched).
  The donors are the same five cyclic shifts of the sorted order as in the study: 1, 37, 73, 109 and 151.
  The bootstrap uses 2,000 resamples with seed 20261111.
- **Metrics.** BLEU-4 (corpus and sentence), METEOR, CIDEr-D, and CLIPScore, with the same scorer code and versions as the study.
- **Analysis.** `scripts/analyze_region_study.py`, with the same table, the same 15 contrasts (`CONTRASTS`), and the same interval method.
  For each image, the script averages a metric over the three seeds of each arm. Then it resamples images (2,000 times, seed 20261130) and gives the 95% percentile interval of the mean difference.
  The interval does not include training randomness beyond the three seeds.
- **No baselines on test.** No BLIP captions exist for the test images. This run does not make them.
- **Outputs in git.** `results/sealed-test/region-study-test.json`, `results/sealed-test/region-study-test.md`, and `results/sealed-test/grounding-gap-test.json`. These files hold aggregates only.
  Per-image scores, captions, photos, and references stay in `outputs/sealed-test/`.
- **Not in this run.** The object-swap and order probes, the hallucination proxy, and the metric panel stay on the confirmation images.

## Primary and secondary contrasts

- **Primary.** The six contrasts that we fixed before any region-study score: C - P, G - C, BC - C, BG - BC, BGK - BG, and BG - G.
  The primary measure is CIDEr-D with greedy decoding, because greedy decoding is the primary decoder of the study.
  Beam search, METEOR, CLIPScore, and sentence BLEU-4 are also reported.
- **Secondary.** The nine control and hybrid contrasts that we added after the first results: GR - G, GB - GR, GB - BG, GR4 - BG, GR4 - GR, GR16 - GR, OC - GR, OC - GR16, and OC - BG.
- **Multiplicity.** There are 120 intervals (15 contrasts, 2 decodes, 4 metrics), with no correction. Some intervals can exclude zero by chance.

## How each finding is judged

These rules are fixed now. For each contrast, decode, and metric, compare the test result with the confirmation result:

| Confirmation interval | Test result | Label |
|---|---|---|
| Excludes zero | Same sign, and the interval excludes zero | Held |
| Excludes zero | Same sign, and the interval includes zero | Weakened |
| Excludes zero | Opposite sign | Reversed |
| Includes zero | Interval includes zero | Still no effect |
| Includes zero | Interval excludes zero | New effect |

## OC claim rule

The rule comes from `docs/final-scope.md` and does not change. The test result decides it:
if the lower end of the OC - GR CIDEr-D interval (greedy) is above -0.04, the claim is "a third fewer visual tokens (43 against 65), at most 0.04 CIDEr-D lower". If it is not, we report the loss.
On the confirmation images the lower end was -0.043, so the claim missed by 0.003.

## Stop rule

- The run happens one time. After any test score exists, nobody changes the checkpoints, settings, metric code, image IDs, contrasts, or judging rules.
- If a pipeline bug shows after any test score exists, stop. Record the bug in this file and report it. Do not run again without telling anyone.
  Another run needs the owner's decision, and the report must call it a second run.
- A crash before any test score exists (in the extractor or the caption step) can be fixed and the step run again. Record each such case as a deviation.

## Checkpoints

| Arm | Seed | Best epoch | SHA-256 of `best.pt` |
|---|---:|---:|---|
| P | 17 | 7 | `b780d80a763b1565ac819958938eeef9dc997d98852099d43de2cfd881b3c0da` |
| P | 29 | 6 | `9a95bd72eaf0a98b173ceef8c4a447c285998f4f7726a5a0e6b3bb621c7828da` |
| P | 43 | 5 | `3be8dc45f183b2c924f26f13cbf069baf4a7af4219a3835571ae0804bd953eae` |
| C | 17 | 7 | `2c1673b4658c77038693441e56f4783122478052ba03c281d578ec047d210681` |
| C | 29 | 6 | `4bd6be9e68da501acf7ef18b3d54210f8fc04630507e6900869cb0eb1aa0a7ec` |
| C | 43 | 5 | `5bdd1b31a0cc84a848e988047b71f21db4f2cc4085a69fe1d7178956baec6d94` |
| G | 17 | 7 | `4d0c9f03896827ab94031f18ea4429652e3672e363a5d77f13b28f3ea8d5088b` |
| G | 29 | 6 | `42783ab52c00eae2ba5f507e540aff2615520c02057b0401795d6e3b417ab3bc` |
| G | 43 | 5 | `bf3540c05aaea3e1ed39a091b7b97d5a7c5e3612773587f1ad4016fedc85ed26` |
| BC | 17 | 7 | `cc8b18b36dcf4b446fe5d7ffa95dd72f1c1e9f6822807c24855d3bc05833249c` |
| BC | 29 | 7 | `05136264e5dc2fc37110211c1f02fd0cdfa65d2c3e7fca44e24beb047092f956` |
| BC | 43 | 5 | `03aae4344769cdc9d20275d412b2f3772f20f06eace8664b0802aa95512740fd` |
| BG | 17 | 6 | `afce814354badfe7e4acca85b8ca207759a7a64e72db390f6024849fc9aadaac` |
| BG | 29 | 7 | `77bcd3163f38fca62546b93e8738317c6eedc0fbcb1f4c30e91b09e7af9256c4` |
| BG | 43 | 7 | `a8eca7da1b5d78932df171904f488c9b5af26a7a957b39ac452d38721f2024dd` |
| BGK | 17 | 7 | `71afa5e4c3eef2667c0662252343b02693e03d6c0f66af7a55a50c86049fd06a` |
| BGK | 29 | 6 | `5be18677e76797235ed9bbecec004e01ed254ae413ff056819dd4951db208734` |
| BGK | 43 | 5 | `7b0d7a49fe75c3017b728c18f236f9fe4b9f005f7bdde8c3701ade6a514699ed` |
| GR | 17 | 7 | `254df0d43fa855ff27e14b7858c5a1632360c2e0a5086b4265b85748ea12b241` |
| GR | 29 | 6 | `b5887a2e1aec60e53e0105792df7657cfb27cb56228bd4b9694beb483f1cf414` |
| GR | 43 | 5 | `8498fb5032ccb3f9dda58cf593f92bd27711d023d64dd3fa6f4ddecd99ee9dbe` |
| GB | 17 | 6 | `2aa3ff180730600d4596da759b72c7c15f8943174b15c27cf86ec65467f2113c` |
| GB | 29 | 6 | `5e714c844cc792549345435ae5de9ee73adc6c55ddb32a519b527f23ac6fb16e` |
| GB | 43 | 6 | `fe8a6865488644c94ce88b8feee094eefbe50eca1587f28219961233e3111d28` |
| GR4 | 17 | 6 | `8b2bbdf9e67bf9e618ba803f9e0f50abc46542438dd2763c190ceea3bb31191e` |
| GR4 | 29 | 6 | `bea79d866a4c095d1fb09750de84e8b0260910137d8449df895df7621049a48a` |
| GR4 | 43 | 7 | `74992a7fd99a39b3b06fde373c90a768586e92ea9941f74bedcfe77ebeb84946` |
| GR16 | 17 | 7 | `136ec6d73cbdc039897200a6728de28f482360598c5acbb075749d0e9e3ae746` |
| GR16 | 29 | 6 | `522ee04f1ab8a246bbae7aa75b9fd314d9006ab5a3df3c6e8a6907aad313afa2` |
| GR16 | 43 | 5 | `095a478a6dcfd1b2228537c6644bbc6e590f578c3169456fae0e11f59c998377` |
| OC | 17 | 6 | `4a732961c2c5301ca1c1847d0ed616def16a071db38643085d4a7e9562df792e` |
| OC | 29 | 6 | `426e40cf05f7d30ea482c114348aa178132a486185394efc2d7b6c31f9a15d0e` |
| OC | 43 | 7 | `4f999facb846176d0ec0b1216667c13df1b4e23b86ee93cc1f5eb8437353c9fd` |

## Deviations

None at the freeze. After the freeze:

1. **Commit in the run log.** The pipeline code is commit `61230fd`. Two other commits (`2d46276` and `914d0fc`, the metric-fusion check) landed while the test ran, so `results/sealed-test/run-log.json` names `914d0fc`.
   Those two commits change only `scripts/fusion_check.py`, `docs/metric-study.md`, and `results/metric-panel/fusion.*`. The run uses none of these files. The fusion check possibly used the GPU at the same time. This changes the run times only.
2. **More output files.** Besides the three planned files, `results/sealed-test/` holds `run-log.json` (commands, times, and the SHA-256 of each test caption file) and `comparison.json` and `comparison.md` (all 120 test results next to the confirmation results, with labels).
   All of them hold aggregates only. The judging code (`run_sealed_test.py --mode compare`) was in commit `61230fd`, before the test run.
3. **Confirmation numbers in the test file.** `region-study-test.json` and `region-study-test.md` copy the training summaries of the runs. These include the BGK box accuracy on the confirmation boxes. The file labels it "confirmation boxes".
4. **Token counts in the OC claim.** The claim text says "43 against 65". The mean on the test images is 44.5 OC tokens against 65 GR tokens, which is 32% fewer. The rule depends on the interval only, so its result does not change.

There were no crashes, no repeated steps, and no change to any frozen part.

## Results

The run happened one time, on November 30, 2026, from 17:43 to 17:59 EST: 968 seconds in total.
The steps took 63 s (test features), 170 s (66 caption files), 720 s (scorer), and 11 s (analysis).
The check before it took about 15 minutes, with the rebuilt cache.

### The check before the test run

All four checks passed before any test image went through the pipeline:

1. The rebuilt train and validation cache has the same file hashes as the study cache (`77b49fe2...` for the grid and `81e098a7...` for the regions). So all 7,000 images are equal, not only the 200 confirmation images.
2. From the study cache, all 66 caption files match the study files, field by field, except the latency.
3. From the rebuilt cache, the same is true.
4. The analysis of the captions of step 3 is byte-identical to `results/region-study/region-study.json`.

### What the test run covers

- 1,000 test images. The scorer reports the image hash `dcb37c9f...`, which is the frozen hash. 66 caption files.
- The test images have 6.1 boxes per image on average (median 4), against 6.2 on the train and validation images.
- Aggregates: `results/sealed-test/`. Per-image scores and captions: `outputs/sealed-test/`, which is not in git.

### Main contrasts, test against confirmation

Each cell gives the difference and its 95% interval. The label applies the rule in "How each finding is judged".
The first six rows are the primary contrasts. `results/sealed-test/comparison.md` has all 120 results.

**CIDEr-D, greedy decoding (the primary measure)**

| Contrast | Test, 1,000 images | Confirmation, 200 images | Label |
|---|---|---|---|
| C - P | -0.018 [-0.033, -0.002] | +0.003 [-0.036, +0.042] | New effect |
| G - C | -0.007 [-0.020, +0.006] | -0.002 [-0.036, +0.035] | Still no effect |
| BC - C | -0.056 [-0.075, -0.036] | -0.084 [-0.127, -0.041] | Held |
| BG - BC | +0.007 [-0.008, +0.021] | +0.002 [-0.034, +0.038] | Still no effect |
| BGK - BG | -0.019 [-0.036, -0.002] | +0.009 [-0.029, +0.049] | New effect |
| BG - G | -0.042 [-0.062, -0.021] | -0.080 [-0.130, -0.032] | Held |
| GR4 - GR | -0.092 [-0.115, -0.070] | -0.077 [-0.130, -0.027] | Held |
| GR16 - GR | -0.037 [-0.053, -0.020] | -0.036 [-0.082, +0.005] | New effect |
| GR4 - BG | -0.045 [-0.064, -0.025] | -0.032 [-0.079, +0.015] | New effect |
| OC - GR | -0.008 [-0.024, +0.009] | -0.002 [-0.043, +0.035] | Still no effect |

**CIDEr-D, beam search with 3 beams**

| Contrast | Test, 1,000 images | Confirmation, 200 images | Label |
|---|---|---|---|
| C - P | -0.009 [-0.024, +0.007] | -0.017 [-0.051, +0.018] | Still no effect |
| G - C | -0.006 [-0.020, +0.008] | +0.039 [+0.010, +0.065] | Reversed |
| BC - C | -0.055 [-0.074, -0.035] | -0.052 [-0.096, -0.010] | Held |
| BG - BC | +0.003 [-0.012, +0.017] | +0.014 [-0.019, +0.049] | Still no effect |
| BGK - BG | -0.012 [-0.030, +0.004] | +0.007 [-0.033, +0.044] | Still no effect |
| BG - G | -0.046 [-0.067, -0.025] | -0.077 [-0.125, -0.031] | Held |
| GR4 - GR | -0.074 [-0.095, -0.053] | -0.110 [-0.161, -0.064] | Held |
| GR16 - GR | -0.037 [-0.053, -0.022] | -0.048 [-0.090, -0.010] | Held |
| GR4 - BG | -0.025 [-0.046, -0.007] | -0.058 [-0.102, -0.017] | Held |
| OC - GR | +0.002 [-0.014, +0.019] | -0.030 [-0.069, +0.010] | Still no effect |

**METEOR, greedy decoding**

| Contrast | Test, 1,000 images | Confirmation, 200 images | Label |
|---|---|---|---|
| C - P | -0.006 [-0.011, -0.001] | -0.008 [-0.021, +0.004] | New effect |
| G - C | -0.001 [-0.006, +0.003] | +0.004 [-0.006, +0.014] | Still no effect |
| BC - C | -0.015 [-0.021, -0.009] | -0.012 [-0.026, +0.002] | New effect |
| BG - BC | +0.002 [-0.002, +0.007] | +0.002 [-0.008, +0.012] | Still no effect |
| BGK - BG | -0.005 [-0.010, +0.001] | -0.005 [-0.016, +0.007] | Still no effect |
| BG - G | -0.012 [-0.018, -0.005] | -0.013 [-0.028, +0.001] | New effect |
| GR4 - GR | -0.019 [-0.026, -0.013] | -0.015 [-0.030, -0.002] | Held |
| GR16 - GR | -0.007 [-0.012, -0.002] | -0.009 [-0.022, +0.004] | New effect |
| GR4 - BG | -0.008 [-0.014, -0.002] | -0.005 [-0.018, +0.010] | New effect |
| OC - GR | +0.002 [-0.003, +0.007] | +0.003 [-0.008, +0.014] | Still no effect |

**CLIPScore, greedy decoding**

| Contrast | Test, 1,000 images | Confirmation, 200 images | Label |
|---|---|---|---|
| C - P | -0.002 [-0.004, +0.001] | -0.008 [-0.013, -0.003] | Weakened |
| G - C | -0.001 [-0.003, +0.001] | +0.005 [+0.000, +0.009] | Reversed |
| BC - C | -0.014 [-0.016, -0.011] | -0.019 [-0.026, -0.013] | Held |
| BG - BC | +0.003 [+0.001, +0.006] | +0.007 [+0.002, +0.012] | Held |
| BGK - BG | -0.006 [-0.009, -0.004] | -0.006 [-0.012, +0.001] | New effect |
| BG - G | -0.009 [-0.012, -0.006] | -0.017 [-0.024, -0.009] | Held |
| GR4 - GR | -0.017 [-0.020, -0.014] | -0.020 [-0.027, -0.013] | Held |
| GR16 - GR | -0.006 [-0.009, -0.004] | -0.009 [-0.015, -0.003] | Held |
| GR4 - BG | -0.006 [-0.009, -0.003] | -0.008 [-0.015, -0.001] | Held |
| OC - GR | -0.000 [-0.003, +0.002] | +0.002 [-0.004, +0.006] | Still no effect |

### Arm means

Means over the three seeds. CIDEr-D is on its 0 to 10 scale.

| Arm | CIDEr-D greedy, test | CIDEr-D greedy, confirmation | CIDEr-D beam3, test | CIDEr-D beam3, confirmation | METEOR greedy, test | CLIPScore greedy, test |
|---|---:|---:|---:|---:|---:|---:|
| P | 0.661 | 0.718 | 0.698 | 0.737 | 0.430 | 0.745 |
| C | 0.643 | 0.720 | 0.689 | 0.720 | 0.424 | 0.744 |
| G | 0.636 | 0.719 | 0.683 | 0.758 | 0.423 | 0.742 |
| BC | 0.587 | 0.637 | 0.634 | 0.667 | 0.409 | 0.730 |
| BG | 0.594 | 0.639 | 0.637 | 0.681 | 0.411 | 0.733 |
| BGK | 0.575 | 0.648 | 0.625 | 0.688 | 0.406 | 0.727 |
| GR | 0.641 | 0.684 | 0.686 | 0.733 | 0.423 | 0.744 |
| GB | 0.620 | 0.712 | 0.664 | 0.737 | 0.423 | 0.744 |
| GR4 | 0.549 | 0.607 | 0.612 | 0.623 | 0.403 | 0.727 |
| GR16 | 0.604 | 0.649 | 0.648 | 0.685 | 0.415 | 0.738 |
| OC | 0.634 | 0.682 | 0.688 | 0.703 | 0.425 | 0.744 |

### What held, what weakened, what reversed

- **Detected boxes caption worse than grid cells. This held.** BC - C and BG - G held for CIDEr-D with both decodes and for CLIPScore. Under METEOR the two contrasts now exclude zero.
  On the test images the loss is about half to two thirds of the confirmation size: -0.056 against -0.084 for BC - C, and -0.042 against -0.080 for BG - G (CIDEr-D, greedy).
- **Fewer and larger visual pieces cost. This held, and it is stronger.** GR4 - GR held for all four measures. GR16 - GR held under beam search and CLIPScore, and it now excludes zero under greedy CIDEr-D and METEOR too.
  Four uniform tiles are worse than the detected boxes with both decodes (GR4 - BG): -0.045 CIDEr-D under greedy decoding (a new effect) and -0.025 under beam search (held).
- **Grid geometry has no benefit. The confirmation gain reversed.** G - C under beam search was +0.039 [+0.010, +0.065] on the confirmation images. On the test images it is -0.006 [-0.020, +0.008]. The small CLIPScore gain of G - C reversed in the same way. G - C under greedy decoding stays at no effect.
- **ORT box geometry (BG - BC) has no effect on CIDEr-D or METEOR.** The small CLIPScore gain held: +0.003 [+0.001, +0.006].
- **Two small new costs.** The content relation block (C - P) is slightly worse under greedy decoding: -0.018 CIDEr-D and -0.006 METEOR. The per-box classification loss (BGK - BG) is slightly worse: -0.019 CIDEr-D under greedy decoding and -0.006 CLIPScore. Neither excludes zero under beam-search CIDEr-D.
- **Control arms.** GR - G under greedy decoding was -0.035 [-0.069, -0.002] on the confirmation images. On the test images it is +0.005 [-0.010, +0.020] (reversed). So the region model costs nothing when it reads the same 64 grid cells.
  GB - BG held for all measures: grid cells added to the boxes help. GB - GR is now slightly negative for CIDEr-D (-0.021 greedy, -0.022 beam): boxes added to the grid cells do not help.
- **The hybrid OC.** OC - GR stays at no effect for all four measures. OC is better than 16 tiles and better than the box features with both decodes: OC - GR16 is +0.029 and OC - BG is +0.040 (CIDEr-D, greedy), and both intervals exclude zero.
- **All 120 results.** 43 held, 7 weakened, 6 reversed, 33 still show no effect, and 31 show a new effect.
  The test intervals are about 2.3 times narrower than the confirmation intervals (1,000 images against 200), so small differences now exclude zero. Nine of the ten new CIDEr-D effects are smaller than 0.05. With 120 intervals and no correction, some can be chance.
- **Scores are lower on the test images for every arm.** The CIDEr-D of G under greedy decoding is 0.636 on the test images, against 0.719 on the confirmation images. The order of the arms stays almost the same.
  The grid arms (P, C, G, GR, OC) score highest, and the box arms (BC, BG, BGK) and GR4 score lowest.
- **The blind share of the metrics held.** For the 66 test caption files, a caption keeps 60% of its CLIPScore on a donor image (0.585 to 0.619), against 61% on the confirmation images. For CIDEr-D the value is 8% on both image sets.

### OC claim rule

On the test images, the OC - GR CIDEr-D interval (greedy) is [-0.024, +0.009]. Its lower end is above -0.04, so **the claim holds**:
OC uses a third fewer visual tokens than GR (44.5 against 65 on the test images) and loses at most 0.04 CIDEr-D. The point estimate is -0.008.
On the confirmation images the same claim missed by 0.003.
