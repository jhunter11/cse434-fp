# Stage 4 sealed run: the fused score on the test images

Status: protocol frozen on November 30, 2026, before any number that this file describes exists.
The owner approved steps 1 to 5 of Part D of `docs/stage4-plan.md` in the chat on November 30, 2026.
The "Results" section comes after the run. The sections above it do not change after the freeze commit.

## Why this run exists

The fused score F adds the z-scores of CLIPScore and BERTScore F1. Commit 2d46276 fixed the rule, and commit 914d0fc scored it on the 200 confirmation images.
There, F had the highest worst case of the nine scores over the three tests. We noticed this after the run, so it is a post-hoc result.
This run tests that claim one time on the 1,000 test images. No metric study has scored these images.
The same run measures how well each score agrees with human ratings (Flickr8k-Expert), which exist only for these images.
A paraphrase control on training references checks what the role-swap test measures.

## What is fixed

- **Rule F**. F = z(CLIPScore) + z(BERTScore F1), with z(x) = (x − mean) / sd.
  The statistics come from `results/metric-panel/fusion.json` (SHA-256 `418770e1952d079026a25940b1af29e0122831384a41a7738d503fb09d4c0b9e`):
  - CLIPScore: mean 0.7250729981913335, sd 0.09372185892266229.
  - BERTScore F1: mean 0.5496699942151705, sd 0.12931223329439265.
  No new data changes these values.
- **The nine scores**. Sentence BLEU-4, METEOR, CIDEr-D, CLIPScore, BERTScore F1, sentence-embedding cosine, NLI entailment, RefCLIPScore, and F.
  Each score uses the same code, models, revisions, and settings as `results/metric-panel/metric-panel.json` and `results/metric-panel/fusion.json` (field `scorer_provenance`).
- **Software**. `C:\Python314\python.exe` with torch 2.12.0.dev20260407+cu128 and transformers 5.5.0 on the RTX 5070, as in the panel run.
- **Images**. The 1,000 images with split `test` in `data/flickr8k.jsonl` (SHA-256 `cbb67c8a9abd5096e47ae411ed4706f4c93aaba2edb03c49c6f345d07f0f4f70`).
  The sorted list is `configs/partition/test-ids.json` (SHA-256 `36a6459fd4c51235f1de98570a35e4347a45401bed2cda9a293cf7a538372ad8`).
- **Intervals**. 95% percentile bootstrap over images, 2,000 resamples, seed 20261130, as in the panel.

## The three tests on the test images

Each test compares a correct text with a wrong one. Its value is the share of comparisons in which the score prefers the correct text. Ties count one half.

1. **Own image**. The greedy captions of the 18 study runs: arms P, C, G, BC, BG, and BGK, seeds 17, 29, and 43.
   The captions are the sealed-run files `outputs/sealed-test/test-region-<arm>-s<seed>.jsonl`. They do not change.
   Each caption gets a score on its own image and on five donor images. The donors come from the cyclic shifts 1, 37, 73, 109, and 151 of the sorted test IDs.
   The correct text is the caption on its own image. The wrong text is the same caption on a donor image.
2. **Object swap**. Probe N1, variant `swap1`, of `scripts/region_probes.py`, with probe seed 20261130.
   It runs on the test cache `outputs/sealed-test/cache/` with the 18 checkpoints that `docs/sealed-test.md` lists by hash.
   The correct text is the original caption, and the wrong text is the caption after the swap. Both get a score on the own image. Only captions that the swap changed count.
3. **Role swap**. The rule of `scripts/role_swap_check.py` on the references of the 1,000 test images.
   The correct text is the reference, and the wrong text is the swapped reference.
   CLIPScore uses the image. The reference metrics use the other four references. RefCLIPScore and F combine these two inputs as in `fusion.json`.

## Pre-registered predictions

| ID | Data | Prediction |
|---|---|---|
| P1, primary | Test images | Take the lowest of the three test values of each of the nine scores. F has the highest of these nine minimums. A tie at full precision counts as a miss. |
| P2 | Test images | F gets 0.96 or more on the own image and 0.79 or more on the object swap. On the role swap, F is from 0.80 to 0.92. |
| P3 | Test images | On the role swap, F is more than 0.02 below the best panel metric. So the old success rule of `fusion.json` fails again. |
| P4 | Flickr8k-Expert | The Kendall tau-c of F is higher than that of CLIPScore and higher than that of BERTScore F1 |
| P5 | Training references | Share of pairs that prefer the passive paraphrase to the role swap: F below 0.70, BERTScore F1 below 0.60 |

## Decision rules

- **Success**. P1 holds.
- **Drop the claim that F is our method**. On the test images, a panel metric or RefCLIPScore has a higher minimum than F.
  Stage 4 then says that no rule beat the best single score, in the same voice as a positive result.
- **Drop F as a general-purpose score**. On Flickr8k-Expert, the tau of F is more than 0.02 below the tau of CLIPScore.
- **P2 to P5**. Each one is reported as held or missed. They do not change the success rule.

## Flickr8k-Expert protocol

- **File**. `data/flickr8k/ExpertAnnotations.txt` (SHA-256 `56c2b1a9e1a46ba73b8b151abd7c3c8b1676fbacadb559d0c2eb6524b166cf4f`), 5,822 rows.
  Each row gives a rated image, a candidate caption ID (`<image>#<k>`), and three expert ratings from 1 to 4. Every rated image is a test image.
- **Candidate text**. `data/flickr8k/Flickr8k.token.txt` (SHA-256 `1e1f3a371ba1a1bf742e6930521c037e046b2bf3fcc2390ba8405e0301ed7689`).
  Its captions `#0` to `#4` are equal to the references in the manifest.
- **Exclusion**. 158 rows rate a caption of the rated image itself. That caption is also one of its references, so these rows are removed. 5,664 rows stay.
- **Score inputs**. The image is the rated image. The references are its five captions.
- **Judgments**. Each of the three ratings counts as one judgment, so there are 16,992 pairs of score and rating.
- **Measure**. Kendall tau-c, `scipy.stats.kendalltau(score, rating, variant="c")`, for each of the nine scores.
- **Differences**. tau(F) − tau(CLIPScore) and tau(F) − tau(BERTScore F1), with a 95% bootstrap over rated images (2,000 resamples, seed 20261130).
  The intervals are reported only. P4 uses the point values.
- **Limit**. This protocol is our memory of the CLIPScore paper (Hessel et al., 2021). We did not check it against the paper (Part C, question Q3).
  So the results compare our scores with each other, not with published numbers.

## Paraphrase control (P5)

- **Data**. The references of the 6,000 training images. The rule is `scripts/passive_paraphrase.py` at the freeze commit.
  It gives 109 pairs from 80 images. These references are text only, so no trained model has seen a test image through them.
- **Pairs**. Each pair holds the passive paraphrase and the role swap of the same reference.
  CLIPScore uses the image. The reference metrics use the other four references, as in the role-swap test.
- **Value**. The share of pairs in which the score prefers the passive. Ties count one half.
  The interval is a 95% cluster bootstrap over images (2,000 resamples, seed 20261130).
- **Secondary**. On the same pairs: original against role swap, and original against passive.
- **Power**. With 109 pairs, a share near 0.7 has a 95% interval about 0.18 wide. P5 can detect large effects only.
- **Grammar check**. We read 50 outputs (seeded sample, seed 20261130) before any score. All 50 are grammatical.
  In 3 of them, a trailing clause such as "while skating" can now read as about the other entity. The sample is in `outputs/stage4/passive-sample.txt`, outside git, because it holds Flickr8k text.

## Checks before any test number

The changed scripts take the split, the image IDs, the input files, and the output folder as parameters. Before any test image goes through them, they must give the confirmation results again:

1. **Metric panel**. `results/metric-panel/metric-panel.json`, every field except `seconds`.
2. **Role swap**. `results/metric-panel/role-swap.json`, every field except `seconds`.
3. **Fusion**. `results/metric-panel/fusion.json`, every field except `seconds`. The fixed z statistics must give the same F values as the statistics that the run computes.
4. **Probes**. The N1 `swap1` captions of the 18 runs on the confirmation images must be equal to `outputs/region-study/probes/<run>-swap1.jsonl`.

A value that differs only in floating-point noise on the GPU (below 1e-6) is recorded as a deviation. Any other difference stops the run until we find and fix the cause.

## Order of the run

1. Freeze commit: this file, the passive rule, and its tests. Push.
2. The checks above, on the confirmation images.
3. The paraphrase control (P5) on training references.
4. The sealed run, one time: probe N1 on the test images, score the three tests, compute F, and compute tau on Flickr8k-Expert.
5. Results, under this protocol.

## Outputs

- **In git**. `results/metric-panel/sealed/stage4-sealed.json` and `.md`, and `results/metric-panel/sealed/paraphrase.json` and `.md`. These files hold aggregates only.
- **Not in git**. `outputs/stage4/`: probe captions, scores for each item, the grammar sample, and the scores for each Expert row. Flickr8k photos, captions, references, and ratings stay out of the public repository.

## Stop rule

- The sealed scoring happens one time. After any test number exists, nobody changes the rule, the statistics, the scores, the image IDs, the tests, or the decision rules.
- If a pipeline bug shows after any test number exists, stop. Record the bug in this file and report it. Do not run again without telling anyone.
  Another run needs a decision of the owner, and the report must call it a second run.
- A crash before any test number exists can be fixed, and the step can run again. Record each such case as a deviation.

## Deviations from the plan

1. **Passive rule**. Part D said that the rule takes a verb of one present-tense word. That rule converts 52 of the 915 role-swap pairs on training references.
   We widened it before any passive score existed. It also takes "is" with the "-ing" form, an "in" phrase after the first noun, and an "in" phrase after the second noun, which moves with that noun. The wider rule gives 109 pairs.
2. **Grammar reader**. Part D said that the team reads the 50 outputs. The assistant read them. The sample file is ready for the team to check.

## Results

The sealed run happened one time on November 30, 2026. It came after the freeze commit (15468b1) and the script commit (f47f298).
Aggregates: `results/metric-panel/sealed/` (`metric-panel-test.json`, `role-swap-test.json`, `fusion-test.json`, `probes-swap1-test.json`, `paraphrase.json`).

### Test sizes

- **Own image.** 1,000 test images, 18 runs, 5 donors each.
- **Object swap.** 16,766 changed captions from 998 images.
- **Role swap.** 159 pairs from 93 images.

### The nine scores on the test images

Each cell is the share of pairs that prefer the correct text, with its 95% interval. The minimum is the lowest of the three values.

```text
Score               Own image            Object swap          Role swap            Minimum
Sentence BLEU-4     0.894 [0.886,0.903]  0.730 [0.718,0.743]  0.730 [0.664,0.790]  0.730
METEOR              0.899 [0.891,0.907]  0.748 [0.735,0.760]  0.679 [0.604,0.743]  0.679
CIDEr-D             0.939 [0.933,0.945]  0.733 [0.720,0.745]  0.755 [0.681,0.820]  0.733
CLIPScore           0.980 [0.977,0.983]  0.825 [0.813,0.837]  0.660 [0.573,0.741]  0.660
BERTScore F1        0.923 [0.915,0.931]  0.762 [0.750,0.775]  0.887 [0.834,0.935]  0.762
Sentence embedding  0.974 [0.971,0.978]  0.838 [0.828,0.849]  0.736 [0.654,0.806]  0.736
NLI entailment      0.897 [0.888,0.904]  0.785 [0.773,0.797]  0.736 [0.658,0.813]  0.736
RefCLIPScore        0.984 [0.982,0.986]  0.836 [0.825,0.846]  0.648 [0.560,0.731]  0.648
F                   0.981 [0.978,0.984]  0.833 [0.823,0.844]  0.830 [0.767,0.888]  0.830
```

### Verdicts

- **P1 held**. F has the highest minimum: 0.830. The next highest is BERTScore F1 at 0.762. The success rule is met.
- **P2 held**. F: own image 0.981, object swap 0.833, role swap 0.830.
- **P3 held**. On the role swap, F is 0.057 below BERTScore F1, so the old success rule fails again.
- **P4 not run**. Every rated image of Flickr8k-Expert is a test image. The owner will decide this step again before it runs. No Expert number exists.
- **P5 held** (training references, commit 01d1163). F prefers the passive paraphrase in 0.523 of pairs, and BERTScore F1 in 0.569. The interval of BERTScore F1 includes 0.60, so this part holds on the point value only.
- **Drop rules**. Neither drop rule for the panel triggered. The Expert drop rule waits for P4.

### Deviations

1. **Expert step paused**. Before the Expert step started, the owner asked us to stop at any overlap with the test images. We renamed `scripts/expert_agreement.py`, so the run stopped at that step. We restored the name after the run. The file content did not change.
2. **Cross-check**. Two code paths score CLIPScore and BERTScore F1 on the same pairs: the panel and the fusion run. On the test images, their values are equal.
3. **Reading**. On the role swap, every score is lower on the test images than on the validation references. F and BERTScore F1 keep the two highest minimums, in the same order.
