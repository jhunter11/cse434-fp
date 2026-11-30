# Metric study: which caption metrics register grounding?

Status: run on November 30, 2026. Every result is exploratory.
The own-image and object-swap tests use the 200 confirmation images. The role-swap test uses the references of the 1,000 validation images. The test images stay sealed.
Files: `results/metric-panel/` (`metric-panel.md`, `role-swap.md`, and their JSON files).

## Question

The grounding gap scores a caption on its own image and on other images.
Its "blind share" is the score on other images divided by the score on the own image.
The blind share depends on the zero point of each metric, so it cannot compare one metric family with another.
This study asks three pairwise questions instead. A pairwise answer does not depend on the scale or the zero point of a metric.

1. **Own image**. Does the metric score a caption higher on its own image than on a donor image?
2. **Object swap**. A decoder writes a new caption after an object swap (N1, variant `swap1`). Does the metric score the original caption higher?
3. **Role swap**. A rule swaps the two people or animals in a reference sentence. For example, "a man chases a dog" becomes "a dog chases a man". Does the metric score the original sentence higher?

Each answer is a share of pairs. Ties count one half. A value of 0.5 means that the metric cannot see the difference.

## Metrics

| Metric | Family | What it compares |
|---|---|---|
| Sentence BLEU-4 | n-gram | Word sequences against the references |
| METEOR | n-gram and synonyms | Word matches with WordNet synonyms |
| CIDEr-D | n-gram, tf-idf weighted | Word sequences, with rare words weighted up |
| CLIPScore | image-text embedding | One vector for the image and one for the caption |
| BERTScore F1 | contextual token embeddings | Each word, in its context, against the closest word of the best reference |
| Sentence embedding (all-MiniLM-L6-v2) | sentence embedding | One vector for each sentence |
| NLI entailment (DeBERTa-v3-base cross-encoder) | NLI cross-encoder | Reads a reference and the caption together. Reports the best probability that a reference entails the caption |

The pinned model versions are in the provenance of each JSON file.

## Results

| Metric | Blind share (decoders) | Own image (decoders) | Object swap (decoders) | Role swap (references) |
|---|---|---|---|---|
| BLEU-4 | 0.23 | 0.889 | 0.722 | 0.769 |
| METEOR | 0.43 | 0.899 | 0.722 | 0.784 |
| CIDEr-D | 0.08 | 0.937 | 0.718 | 0.847 |
| CLIPScore | 0.61 | 0.973 | 0.812 | 0.693 |
| BERTScore F1 | 0.67 | 0.923 | 0.753 | 0.920 |
| Sentence embedding | 0.24 | 0.970 | 0.814 | 0.744 |
| NLI entailment | 0.08 | 0.897 | 0.766 | 0.834 |

The 95% intervals are in the result files. The own-image and object-swap intervals resample images. The role-swap intervals resample images and keep all pairs of a drawn image.
The decoder columns pool the 18 region-study runs (six arms, three seeds, greedy decoding). The released BLIP models give similar own-image values (0.90 to 0.98).

## Findings

1. **The blind share does not measure grounding across metrics**. CLIPScore keeps 61% of its score on other images. But it prefers the own image in 97% of comparisons. NLI keeps 8%, but it prefers the own image in only 90%. Use the blind share to compare systems on one metric. Use the pairwise preference to compare metrics.
2. **No metric wins all three tests**. Two scores compare one vector per sentence: CLIPScore and the sentence embedding. They do best on the own image (0.97) and on the object swap (0.81). They do worst on the role swap (0.69 and 0.74). BERTScore does best on the role swap (0.92). Its interval [0.872, 0.956] does not overlap the CLIPScore interval [0.612, 0.770].
3. **Word order survives when the comparison keeps word positions**. CLIPScore and the sentence embedding use attention inside their encoders. But they pool each sentence into one vector before the comparison. BERTScore keeps one vector for each word, and n-gram metrics keep word sequences. The NLI cross-encoder reads both sentences together. It beats the single-vector scores on the role swap, but not BERTScore or CIDEr-D.
4. **For the region study**. Every metric sees the object swaps of grid arms more easily than those of box arms (`results/metric-panel/metric-panel.md`, second table). The grid-arm swaps change the caption more.

## What is new and what is not

- The own-image test is the mirror of the PASCAL-50S "HI" pairs (Vedantam et al., 2015). HI swaps the caption. We swap the image and its references.
- The object-swap test is FOIL-style accuracy (Shekhar et al., 2017). Our swapped captions come from trained decoders after a feature swap, not from a word rule.
- The role-swap test is the swap test of ARO (Yuksekgonul et al., 2023), applied to caption metrics on Flickr8k references.
- New in this project: one panel joins the three tests with the grounding gap on the same metrics and systems. The panel also shows that the blind share follows the zero point of each metric.

## Claim limits

- Pairwise preference is not human judgment. No human labels exist for these pairs.
- The role-swap rule makes some sentences that mean almost the same thing ("a homeless person looked at by another man"). It also makes some sentences that a language model can reject without the image, such as "an attack man trained by a dog". Both kinds affect every metric.
- An object-swap caption can differ from the original in more than the object word.
- The NLI and BERTScore models saw no Flickr8k training. CLIP and the sentence-embedding model saw web data of unknown overlap.

## Fusion: one score that catches all three errors (pre-registered)

Written on November 30, 2026, before any fused score existed.

**Why.** No single metric wins all three tests. CLIPScore is best at the own image and the object swap. BERTScore is best at the role swap. A fusion of the two could catch all three kinds of wrong caption.

**The rule, fixed now.**

- F = z(CLIPScore) + z(BERTScore F1). Equal weights. No tuning.
- z uses the mean and the standard deviation of each metric over the own-image captions of the 18 decoder runs (6 arms, 3 seeds, 200 images). These statistics are computed once and then held fixed for every test.
- Each test compares F on the two sides of a pair, as for the single metrics. Ties count one half.

**Baseline.** RefCLIPScore (Hessel et al., 2021): the harmonic mean of CLIPScore and the largest clipped cosine between the CLIP text vectors of the caption and of each reference. The caption and the references use the same text prefix.

**Tests.** The same three tests as the panel: own image (18 runs, 200 images, 5 donors), object swap (the N1-changed captions), role swap (199 pairs). For the role swap, BERTScore and RefCLIPScore use the other four references.

**Success rule.** F "catches all three" if, on each test, its value is at most 0.02 below the best single metric of the panel on that test (0.973, 0.814, 0.920). Otherwise we report which test it loses and by how much.

**Predictions.**

| Test | Prediction for F |
|---|---|
| Own image | 0.96 or higher |
| Object swap | 0.79 or higher |
| Role swap | between 0.80 and 0.92 |
| Overall | F misses the success rule on the role swap, because the CLIPScore change on a role swap is small but not zero. RefCLIPScore scores below F on the role swap |

All of this uses the confirmation images and the validation references, so the result is exploratory. A confirmation needs the sealed test run.

### Fusion result

Script: `scripts/fusion_check.py`. Result: `results/metric-panel/fusion.md`. The CLIPScore and BERTScore values reproduce the panel exactly, so the pairs are the same.

| Score | Own image | Object swap | Role swap |
|---|---|---|---|
| CLIPScore | 0.973 [0.963, 0.981] | 0.812 [0.785, 0.838] | 0.693 [0.612, 0.770] |
| BERTScore F1 | 0.923 [0.905, 0.939] | 0.753 [0.727, 0.781] | 0.920 [0.872, 0.956] |
| RefCLIPScore | 0.979 [0.972, 0.985] | 0.818 [0.792, 0.843] | 0.709 [0.644, 0.770] |
| Fusion | 0.974 [0.965, 0.982] | 0.816 [0.790, 0.840] | 0.889 [0.839, 0.933] |

**Against the success rule.** The fusion fails it. It passes the own image (0.974 against 0.973) and the object swap (0.816 against 0.814). It is 0.031 below BERTScore on the role swap, and the allowed gap was 0.02.

**Against the predictions.** All four held. The own image is 0.96 or higher, the object swap is 0.79 or higher, and the role swap is between 0.80 and 0.92. The fusion missed the success rule on the role swap, and RefCLIPScore scores below the fusion there (0.709).

**What it means.** The fusion keeps the CLIPScore result on the wrong image and the wrong object. It recovers most of the role-swap loss: 0.693 to 0.889. It does not fully reach BERTScore on the role swap.

**Post hoc, not pre-registered.** The lowest of the three values is 0.816 for the fusion. For every single metric of the panel it is 0.753 or less, and for RefCLIPScore it is 0.709. So the fusion has the best worst case of all the scores we tested. We did not plan this comparison, so it is a description, not a test.

**RefCLIPScore**, the standard combination of image and references, does not fix the role swap. It joins CLIP vectors of whole sentences, so it keeps the single-vector problem.

## Reproduce

```powershell
python scripts/metric_panel.py --work outputs/region-study --baselines outputs/study-improve/val-blip-base.jsonl outputs/study-improve/val-blip-large.jsonl
python scripts/role_swap_check.py --manifest data/flickr8k.jsonl --output-dir results/metric-panel
python scripts/fusion_check.py --work outputs/region-study --output-dir results/metric-panel
```

The first command needs the trained region-study runs and the N1 captions from `scripts/region_probes.py`.
