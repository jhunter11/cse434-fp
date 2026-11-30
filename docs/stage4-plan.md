# Stage 4 plan: a score that ranks the correct caption higher

Written on November 30, 2026. This document is a plan. It holds no new result. Part D waits for the approval of the team.

Inputs: `docs/metric-study.md` (the panel and the fusion), `results/metric-panel/` (`metric-panel.md`, `role-swap.md`, `fusion.md`, `fusion.json`), `docs/region-study.md`, `results/region-study/`, and `docs/sealed-test.md`.

## Two facts that change the plan

1. **The sealed test images are no longer untouched for the region study**. The owner approved the region-study test run in chat on November 30, 2026. Its protocol froze in commit a75d915 and its pipeline in 61230fd. It scored the 33 region runs on the 1,000 test images once, and its results are in commit 36f30cc. The metric panel and the fusion have no test number yet. So the test images can still serve as a held-out set for stage 4. That use is a new test run and needs the explicit approval of the team.
2. **The Flickr8k human ratings cover only the test images**. We checked the image IDs only. `ExpertAnnotations.txt` has 5,822 ratings on 1,000 images. `CrowdFlowerAnnotations.txt` has 47,830 ratings on 1,000 images. Every one of these images is in the test split. So any check of a metric against human judgment on Flickr8k touches the sealed images.

## The four stages

| Stage | Question | Main file |
|---|---|---|
| 1 | How do we caption? | `results/region-study/region-study.md` |
| 2 | What errors come up? | `metric-panel.json`, `probes.json`, `role-swap.json`, `hallucination-proxy.json` |
| 3 | How well do current metrics catch them? | `results/metric-panel/metric-panel.md` |
| 4 | Can one score catch all of them? | `results/metric-panel/fusion.md` |

## Part A. Audit of each stage

Stage 1 now has a sealed result. Every other result below uses the 200 confirmation images or the validation references. The team saw those images, so those results are exploratory.

### Stage 1. How we caption

- **Claim**. With a frozen DINOv2 encoder, box decoders write worse captions than grid decoders. The number of visual tokens explains most of the gap.
- **Evidence, sealed test**. `results/sealed-test/region-study-test.json`, 1,000 images, greedy CIDEr-D: G 0.636 and BG 0.594. BG − G is −0.042 [−0.062, −0.021]. BC − C is −0.056 [−0.075, −0.036]. GR4 − GR is −0.092 [−0.115, −0.070]. GR4 − BG is −0.045 [−0.064, −0.025]. OC − GR is −0.008 [−0.024, +0.009], so the OC claim rule holds.
- **Evidence, confirmation**. `results/region-study/region-study.json`, 200 images: BG − G was −0.080 [−0.130, −0.032]. The box gap held on the test images at about half its size.
- **Weakest point**. Our box feature is weak by design. Each box gives one 768-value vector, the average of a 2 x 2 RoIAlign grid over 16 x 16 patches. A grader can say that we tested one weak box encoding, not boxes. Also, the sealed run judged 120 intervals with no correction, so some of its 31 new effects can be chance. One earlier worry is gone: the region pipeline cost (GR − G, −0.035 on confirmation) reversed to +0.005 [−0.010, +0.020] on the test images.
- **Smallest fix**. Name the box encoding as a limit. Report the primary contrasts and the OC rule as the sealed claims. Call the new small effects, such as C − P and BGK − BG, tentative.
- **Status**. Sealed for the primary contrasts and the OC rule. Every other stage stays exploratory.

### Stage 2. What errors come up

- **Claim**. Captions can fail in four ways. They can fit another image, name the wrong object, swap the roles, or name an absent object.
- **Evidence.**
  - Wrong image: the blind share is 0.08 for CIDEr-D and 0.61 for CLIPScore (`metric-panel.json`).
  - Wrong object (N1): grid arms name the donor object in 63% to 65% of captions (`probes.json`). Box arms do so in 39% to 40%.
  - Swapped roles: 199 pairs from the references of 1,000 validation images (`role-swap.json`).
  - Unsupported objects (N3): 4% to 7% of the captions of the study arms, 2% of human references, 17% of BLIP large (`hallucination-proxy.json`).
- **Weakest point**. We made three of the four errors ourselves. We did not find them in decoder output. The wrong-image test moves a caption to another image. N1 edits features, so the decoder gets an input outside its training data. The role swap edits human references with a word rule. Only N3 counts errors that decoders make on their own. N3 has no human labels. It calls a class unsupported when neither the detector nor a reference names it. So a detector miss counts as a caption error.
- **Smallest fix**. Call stage 2 "four error types that we can make or count". Add a human check of N3: the team labels 100 flagged captions from the confirmation images as right or wrong. That gives the precision of N3 for about one person-hour.
- **Status**. Exploratory.

### Stage 3. How well current metrics catch the errors

- **Claim**. No metric of the seven wins all three pairwise tests. The single-vector scores win the wrong image and the wrong object. BERTScore wins the swapped roles.
- **Evidence**. `results/metric-panel/metric-panel.md` and `role-swap.md`. CLIPScore: 0.973, 0.812, 0.693. BERTScore F1: 0.923, 0.753, 0.920. On the role swap, the intervals do not overlap: BERTScore [0.872, 0.956], CLIPScore [0.612, 0.770].
- **Weakest points.**
  1. A pairwise preference is not a human judgment. No human labels exist for our pairs.
  2. The tests check one direction only. Each asks whether a metric prefers the correct side over a wrong side. No test asks whether a metric punishes a correct caption that uses other words than the references. We have not tested that false negative.
  3. The role swap has a plausibility confound. The original is a human sentence. The swap can read as odd, for example "an attack man trained by a dog". A text-only fluency score could win this test. Part of the BERTScore win can come from fluency or word order, not from the image.
  4. Stage 2 lists four errors, but stage 3 tests three. No metric test exists for unsupported objects.
- **Smallest fix**. Add a paraphrase control on training references (Part D). Correlate the metrics with Flickr8k-Expert ratings, which needs the sealed images. For point 4, add a word-replacement test for unsupported objects. Or say that stage 3 covers three of the four errors.
- **Status**. Exploratory.

### Stage 4. Our method

- **Claim**. F = z(CLIPScore) + z(BERTScore F1) ranks the correct caption higher for all three errors.
- **Evidence**. `results/metric-panel/fusion.md`: 0.974, 0.816, 0.889. The rule and its predictions came first, in commit 2d46276. All four predictions held. F missed the success rule on the role swap. It is 0.031 below BERTScore, and the rule allowed 0.02. After the result, we saw that F has the best worst case: 0.816, against 0.753 or less for every single metric and 0.709 for RefCLIPScore.
- **Weakest points.**
  1. We tested one rule on the images that suggested it.
  2. The z statistics come from the same confirmation captions that the tests use.
  3. The result that favours F, the best worst case, is post hoc.
  4. F missed its own success rule.
  5. The tests rank two captions. They do not flag one wrong caption alone, so "catch" claims more than we measured.
  6. Only one published baseline (RefCLIPScore) took part.
  7. BERTScore adds most on the role swap, and that test has only 199 pairs. Its interval is about ±0.05 wide.
- **Smallest fix**. Pre-register the best-worst-case claim now. Test it once on images that nobody has scored with the panel (Part D). Say "ranks the correct caption higher", not "catches".
- **Status**. Exploratory. The rule stays as it is and needs no new fit.

## Part B. The design space for stage 4

### B1. What the three tests reward

Each test compares the two sides of one pair. Two tests keep the image and change the caption: the object swap and the role swap. The own-image test keeps the caption and changes the image. A rule passes a pair when F(correct side) − F(wrong side) is above zero. So only the difference between the two sides counts. The level of the item cancels.

This has two results for any rule F(C, B), where C is CLIPScore and B is BERTScore:

1. **Smooth rules act as weighted sums**. Take a pair whose two sides are close. Then F prefers the same side as a weighted sum of the two metric differences. The weights are the slopes of F at that point. So the arithmetic mean, the product, and the harmonic mean all behave like additive rules with different weight ratios. Their curvature counts only for pairs that are far apart.
2. **Level-based rules discard information**. Min, max, and gates decide by the level of one input. The level varies between items much more than an error changes it. So these rules often ignore the metric that sees the error.

The table gives the weight ratio that each smooth rule implies, in z units. It holds at the mean of the own-image decoder captions. We derived it from the fixed z statistics in `fusion.json`: CLIPScore mean 0.725 and SD 0.094, BERTScore mean 0.550 and SD 0.129. BERTScore uses the baseline rescale, so it can go below zero. These are not results. Role-swap pairs are human references and can sit away from this mean.

| Rule | Weight of BERTScore over weight of CLIPScore |
|---|---|
| z-sum (current) | 1.0 |
| Arithmetic mean of raw scores | 1.4 |
| Geometric mean or product | 1.8 |
| Harmonic mean | 2.4 |

The panel results tell us the direction. More BERTScore weight moves each test toward the BERTScore value. The role swap goes up toward 0.920. The object swap goes down toward 0.753, and the own image toward 0.923. At equal weights the worst test is the object swap (0.816). So we expect a trade-off. More BERTScore weight raises the role swap and lowers the worst case. We also expect that no weight ratio passes the old success rule. The object swap and the role swap pull in opposite directions.

### B2. Form by form

Each form below has three parts: what it assumes, what we predict on the three tests, and why.

**1. Additive, equal weights (the current z-sum).**
- Assumes: a change in each metric is evidence on one shared scale. A large change in one metric can outweigh a small opposite change in the other.
- Predicts: own image near CLIPScore, object swap near CLIPScore, role swap between the two. This is what we saw.
- Why: on a role swap, CLIPScore changes little, so BERTScore decides. F fails a pair when CLIPScore moves a lot in the wrong direction.

**2. Weighted additive, with an angle θ: F = cos θ · z(C) + sin θ · z(B).**
- Assumes: the same as form 1, with a different exchange rate. It has one free parameter. The z-sum is θ = 45°.
- Predicts: a curve. As θ rises, the role swap rises and the object swap falls.
- Why: result 1 of B1. Every smooth two-input rule sits somewhere on this curve near the mean.

**3. Product of experts, or the geometric mean: F = C · B.**
- Assumes: each score acts like a likelihood, and one low score can veto the caption.
- Predicts: against the z-sum, a higher role swap and a lower object swap.
- Why: in log form the product is additive in relative changes, so BERTScore gets about 1.8 times the weight. The veto seldom acts in a pair, because both sides share the image and most words. It needs positive inputs. Rescaled BERTScore can be negative, so the rule needs a floor, which is a hidden parameter.

**4. Min, the weakest link: F = min(z(C), z(B)).**
- Assumes: a caption is only as good as its worst check. It must pass every check.
- Predicts: below the z-sum on all three tests.
- Why: on each side, only the metric with the lower z counts. The level of the item picks that metric, not the error. On the role swap, BERTScore decides only when it is already the lower z on both sides.

**5. Max: F = max(z(C), z(B)).**
- Assumes: a caption is good when any check is good.
- Predicts: the worst rule on the role swap, near CLIPScore or below it.
- Why: CLIPScore stays high for a swapped sentence, so the max stays high too.

**6. Power means: arithmetic, geometric, harmonic.**
- Assumes: the inputs share one scale. The power runs from 1 (arithmetic) through 0 (geometric) and −1 (harmonic) toward min. As it falls, the lower input gets more weight.
- Predicts: the result moves from additive behaviour toward the min. At the mean point, the harmonic mean gives BERTScore about 2.4 times the weight of CLIPScore.
- Why: RefCLIPScore takes the harmonic mean of two cosines on one scale, which is valid there. Our two inputs have different scales, so a raw power mean depends on the units.

**7. One input scales the other, a gate: F = C · g(B).**
- Assumes: BERTScore finds a class of errors by its level, and CLIPScore ranks the captions that pass.
- Predicts: the role swap near CLIPScore (0.69), unless the gate threshold falls between the two sides of most pairs.
- Why: a role swap keeps every word. BERTScore changes its order but hardly its level, so the gate passes both sides. A soft gate (a sigmoid) acts as an additive rule. Its weight depends on where the pair sits on the curve.

**8. A learned combination: logistic regression on the pair differences, with no intercept.**
- Assumes: one set of weights holds across error types and images.
- Predicts: with two inputs, close to the z-sum. With all seven metrics, a small gain at most.
- Why: with two inputs it learns one angle and a scale, so it is form 2 with a fitted θ. With seven inputs it becomes stacking. Equal weights often beat fitted weights out of sample. The fit target matters. A pooled log loss weights each test by its number of pairs: 18,000 own-image pairs, 3,243 object-swap pairs, and 199 role-swap pairs. The fit must weight the tests equally or target the worst case. Fit on one half of the data and test on the other half.

**9. A router that picks the metric by error type.**
- Assumes: the pair shows its error type.
- Predicts: the best single metric on each test (0.973, 0.814, 0.920). It passes the success rule.
- Why it does not count: in our tests the pair does show its type. A role-swap pair has the same words on both sides, and an own-image pair has the same caption. That signal comes from how we built the tests. In real use, one caption arrives with no partner and no error label. Use the router only as an upper bound.

### B3. The same problem in other fields

Each line gives the field, the idea that transfers, and whether it fits our data.

- **Diagnostic tests in series and in parallel**. In series, a positive result needs both tests to agree, which raises specificity. In parallel, one positive test is enough, which raises sensitivity. To flag a wrong caption "in parallel" is the min rule. *Fit*: only for a flagger with a threshold. We have no correct captions in other words to measure specificity. Flickr8k-Expert could supply them, but only on the test images.
- **Sensor fusion**. Weight each sensor by the inverse of its noise variance, as in a Kalman filter. *Fit*: partial. Our metrics see different errors. They are not noisy views of one value. The analogue weights each metric by how well it separates each error type, which needs labels for each type.
- **Signal detection**. For detectors with independent errors, the best rule adds their log-likelihood ratios. *Fit*: yes in principle, because our pairs carry labels. We could fit one curve for each metric on a fit half. CLIPScore and BERTScore errors are probably not independent.
- **Classifier ensembles and stacking**. A meta-model learns from the base outputs on held-out folds. A majority vote gains when each voter beats chance. The errors must also be independent. *Fit*: yes, with the seven metrics as voters on each pair. Correlated metrics, such as CLIPScore and the sentence embedding, cut the gain.
- **Product of experts**. Multiply calibrated probabilities so that each expert can veto. *Fit*: not yet. Our scores are not calibrated probabilities of a correct caption.
- **Forecast combination**. Equal weights often beat fitted weights out of sample. *Fit*: yes. With 199 role-swap pairs, a fitted weight has a large error. This supports the equal-weight z-sum.
- **Decisions with many criteria**. A weighted sum lets criteria trade off. Conjunctive rules, ordered rules, and veto thresholds do not. *Fit*: a veto on the z-sum is a middle form. A side loses when any metric drops by more than v. The veto adds one threshold to pre-register.
- **Voting in safety systems**. A 2-out-of-3 vote tolerates one failed channel. *Fit*: only with three or more metrics. With two metrics it becomes AND or OR.

## Part C. Questions for Gemini Deep Research

Paste each question on its own. Each one names the decision that it informs.

```text
Q1. Prior work on combining image-caption evaluation metrics.
Context: we evaluate image-caption metrics on Flickr8k with three pairwise tests (does the metric prefer the caption's own image over another image; the original caption over a caption with a swapped object; a sentence over the same sentence with its two agents swapped, e.g. "a man chases a dog" vs "a dog chases a man"). CLIPScore wins the first two, BERTScore F1 wins the role swap. An equal-weight sum of z-scored CLIPScore and BERTScore F1 gets close to the best single metric on all three.
Question: What published caption metrics combine two or more signals (for example RefCLIPScore, PAC-S, Polos, FLEUR, BLIP- or ImageReward-style learned metrics, LLM- or VLM-judge metrics such as CLAIR), and how does each combine them (harmonic mean, weighted sum, learned regression, judge prompt)? Which of them report gains over their single components on human-judgment benchmarks (Flickr8k-Expert, Flickr8k-CF, Composite, PASCAL-50S, FOIL), with what numbers?
Decision it informs: whether our z-sum is new or an instance of a known method, and which published combined metric we must add as a baseline.

Q2. Paraphrase robustness and false negatives of caption metrics.
Context: our tests only check whether a metric prefers a correct caption over a corrupted one. We have not tested whether a metric wrongly penalizes a correct caption worded differently from the reference captions (for example passive voice, synonyms, different but true details).
Question: What studies measure paraphrase robustness, or false negatives, of caption and image-text metrics (n-gram metrics, BERTScore, CLIPScore, sentence embeddings, NLI scores)? What benchmarks or perturbation suites exist for this, and what did they find for each metric family? Is there evidence that BERTScore's sensitivity to word order also makes it penalize meaning-preserving reorderings such as active-to-passive?
Decision it informs: whether to add an active-to-passive paraphrase control, and what to predict for BERTScore on it.

Q3. How caption-metric papers validate against human judgments.
Context: Flickr8k-Expert (5,822 ratings) and Flickr8k-CrowdFlower (47,830 ratings) cover the 1,000 Flickr8k test images. We plan to compute, once, the agreement of CLIPScore, BERTScore F1, RefCLIPScore, CIDEr-D and our fusion with these ratings.
Question: What exact protocol do recent metric papers use on Flickr8k-Expert, Flickr8k-CF, Composite and PASCAL-50S: which correlation (Kendall tau-b or tau-c, Spearman), how they handle a candidate caption that is also one of the image's references, how many references they use, how they aggregate the three expert ratings, and what values they report for CLIPScore, RefCLIPScore, BERTScore, CIDEr and SPICE?
Decision it informs: the protocol we pre-register for the human-judgment check, so that our numbers are comparable with published ones.

Q4. Are role-swap tests about grounding or about text plausibility?
Context: we swap the two agents in human reference sentences with a word rule. Some swapped sentences are implausible on their own ("an attack man trained by a dog"). BERTScore prefers the original in 0.92 of 199 pairs, CLIPScore in 0.69.
Question: What does the literature on compositional image-text benchmarks (ARO, CREPE, VL-Checklist, Winoground, SugarCrepe and later work) say about text-only models solving swap-style hard negatives through plausibility or grammar alone? What controls do they recommend (for example plausibility-matched negatives, text-only baselines)?
Decision it informs: whether our role-swap result can be described as grounding, and which control (a text-only language-model baseline or plausibility filtering) we must add before claiming it.

Q5. Combining detectors with complementary blind spots, for ranking rather than classification.
Context: we have two scores, each good at different error types. Our tests are pairwise rankings of two captions for one image, not classification of single captions.
Question: For pairwise ranking or preference tasks, what does theory and empirical work say about linear combinations (equal or fitted weights) versus non-linear ones (product of experts, min or max, harmonic mean, gating, likelihood-ratio fusion, stacking)? Include the forecast-combination puzzle (equal weights beating fitted weights out of sample) and results on ensembles of correlated detectors. When does a non-linear combination beat the best linear one?
Decision it informs: whether to keep the equal-weight z-sum or test a fitted or non-linear rule on held-out data.

Q6. LLM or VLM judges as a third detector.
Context: our combined score needs reference captions for BERTScore. Vision-language judges can score a caption against the image alone.
Question: How reliable are VLM-judge caption metrics on object hallucination, role or relation errors, and wrong-image captions, compared with CLIPScore and reference-based metrics? Report human-correlation results and known failure modes (position bias, verbosity bias, sensitivity to prompt wording), and the compute cost per caption.
Decision it informs: whether a VLM judge belongs in stage 4 as a baseline or as a third input, given one consumer GPU.
```

## Part D. The recommended experiment

### The rule: keep the z-sum, and hold it for one sealed evaluation

We recommend one rule from Part B: the equal-weight additive z-sum, exactly as commit 2d46276 fixed it. It keeps the same z statistics, the same pairs, and no new fit. We turn its post-hoc result, the best worst case, into a pre-registered primary prediction. We test it once on the 1,000 test images. We add a paraphrase control on training references, because it fits in the same cost.

### Why this rule

1. **No forking paths**. The rule and its z statistics existed before any test number. Nothing in this experiment chooses a parameter.
2. **The other forms are reweightings or lose the worst case**. By B1, the smooth forms act as the z-sum with more BERTScore weight. We expect that weight to lower the worst case. The level-based forms (min, max, gate) discard the pair difference.
3. **Equal weights are a strong default**. With 199 role-swap pairs, a fitted weight has a large error (B3, forecast combination).
4. **The sealed images carry the human ratings**. One evaluation can test the worst case on new images. It can also measure agreement with Flickr8k-Expert. That answers the two largest weak points of stages 3 and 4: no human judgment and no false-negative case. Flickr8k-Expert includes correct captions that annotators wrote for other images, so their wording differs from the references.

The runner-up is the fitted angle (form 2). It picks θ for the best worst case on data that nobody has scored. That data is the decoder captions on the 800 search images and the role swaps on the 6,000 training references. It costs about 3 more person-hours. We expect it to land near 45° (B1), so it would mostly confirm the z-sum.

### Pre-registered predictions

Commit these before any new number.

| ID | Data | Prediction |
|---|---|---|
| P1, primary | Test images | Of F, RefCLIPScore, and the seven panel metrics, F has the highest minimum over the three tests |
| P2 | Test images | F: own image 0.96 or more, object swap 0.79 or more, role swap 0.80 to 0.92 |
| P3 | Test images | F misses the old success rule on the role swap again |
| P4 | Flickr8k-Expert | Kendall tau of F is higher than that of CLIPScore and of BERTScore F1 |
| P5 | Training references | Passive paraphrase against role swap: F prefers the paraphrase in less than 0.70 of pairs, BERTScore in less than 0.60 |

P5 explains itself. A passive paraphrase ("a dog is chased by a man") keeps the meaning but changes the order. A role swap ("a dog chases a man") keeps the order of the references but changes the meaning. A score that reads meaning should prefer the paraphrase. A score that matches word order should prefer the swap. We predict that BERTScore matches order. P5 can also fail in the good direction, with F at 0.80 or more. Then the role-swap result reflects meaning, and stage 3 gets stronger.

### Success rule and drop rule

- **Success**. P1 holds: F has the highest minimum on the test images.
- **Drop the claim that F is our method**. On the test images, a single metric or RefCLIPScore has a higher minimum than F. Stage 4 then reports "no rule beat the best single metric" in the same voice as a positive result.
- **Drop F as a general-purpose score**. On Flickr8k-Expert, the Kendall tau of F is more than 0.02 below that of CLIPScore.
- **Stop rule**. A pipeline bug after any test number stops the run. We report it and do not rerun in silence, as in `docs/sealed-test.md`.

### What runs

1. Pre-registration commit: this protocol, the P1 to P5 table, and the passive rule.
2. Passive rule on training references. It applies only where the role-swap rule applies and the verb is one present-tense word, such as "chases". It writes "a Y is chased by a X". A short table holds irregular past participles. The team reads 50 random outputs before any scoring. If more than 5 of them are not grammatical, we fix the rule first. This check makes no metric number.
3. Score the paraphrase pairs with the nine scores (P5).
4. With the approval of the team only: probe N1 on the test images with the 18 study runs. Score the three tests on the test images. Compute Kendall tau on Flickr8k-Expert with the protocol from Q3.
5. Write the results under the frozen protocol, with negative results in the same voice.

### Cost (estimates, not measured)

- **GPU**. About 60 minutes on the RTX 5070. That covers N1 probes on 1,000 images for 18 runs and the NLI cross-encoder for P1. It also covers CLIPScore and BERTScore on about 108,000 own-image items. The paraphrase control takes under 10 minutes.
- **CPU**. METEOR for P1, about 30 minutes.
- **People**. About 4 person-hours: 1 for the passive rule and the 50-sentence check, 2 for the test-split scripts, and 1 for the write-up.

### The decision that waits for the team

- **What**. Whether to score the metric panel and the fusion once on the 1,000 sealed test images. The same run would correlate them with the Flickr8k-Expert ratings, which exist only on those images.
- **Part of**. Stage 4 of the talk and the report. Its claim is that our fused score ranks correct captions higher than any single metric.
- **Where**. Repository `jhunter11/cse434-fp`, branch `final-relational-boxes`. New script for the test split. Results in `results/metric-panel/sealed/`.
- **Why it needs a decision**. The team rule says the test images stay sealed until the team approves a run. The region-study run already uses them with the approval of the owner. The metric panel has not.
- **Effects of each option.**
  - *Approve steps 1 to 5.* Stage 4 gets a held-out result and a human-judgment check. Cost: about 1 GPU hour and 4 person-hours. It can run tonight.
  - *Approve steps 1 to 3 only.* The paraphrase control runs on training references. The test images stay unused by the metric study. Stage 4 stays exploratory, with one new control.
  - *Do nothing.* Stage 4 stays as it is: exploratory, one rule, and a post-hoc best worst case.
- **When**. Before the talk on December 1 if the team wants a held-out result in it. Otherwise before the final report.
- **Recommendation**. Approve steps 1 to 5. The rule cannot change, so the run has no forking path. The human ratings exist only on these images. They answer the largest open weak point of stages 3 and 4.
