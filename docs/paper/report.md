---
title: What Do Caption Metrics Measure, and Do Detected Objects Help a Caption Decoder?
subtitle: An exploratory study on Flickr8k
authors: CaptionBench team, CSE434 final project
date: November 30, 2026
---

## Abstract

We asked two questions about image captioning on Flickr8k. Which automatic caption metrics notice when a caption loses its link to the image? Does a decoder that relates detected objects write better captions than one that relates grid cells? We scored seven metrics on three pairwise tests and trained eleven decoder arms, each with three seeds, on one frozen DINOv2 encoder. No metric won all three tests. BERTScore preferred the original sentence over a role-swapped one in 0.920 of 199 pairs (95% interval [0.872, 0.956]). CLIPScore did so in 0.693 [0.612, 0.770]. Box decoders scored below grid decoders (BC − C, CIDEr-D −0.084 [−0.127, −0.041], 200 images). Control arms traced this deficit mostly to the number of visual tokens. A hybrid arm that keeps fine cells only under detected boxes used a third fewer tokens with no reliable change. Every result comes from 200 validation images that the team had seen, so every result is exploratory.

## 1. Introduction

A caption metric compares a caption with references, with the image, or with both. A high score should mean that the caption describes this image. Two failure cases are common. A metric can reward a fluent caption that fits many images. A metric can also miss a caption that puts the right words in the wrong roles. An example is "a dog chases a man" for a man chasing a dog.

Prior work tests each failure case on its own benchmark. PASCAL-50S pairs ask whether a metric prefers a human caption over a caption of another image [@cider]. FOIL changes one noun in a caption [@foil]. ARO swaps the roles in a sentence [@aro]. We found no study that runs these tests side by side on the same metrics and the same captions. Without that, one cannot tell whether a metric that passes one test fails another.

The second question comes from our midterm decoder. Its relation block relates fixed grid cells. A grid cell has no object extent, so its geometry term reduces to a relative-position bias. The Object Relation Transformer (ORT) relates detected object boxes instead [@ort]. We asked whether boxes help when the encoder, the decoder, and the training recipe stay fixed.

This report adds three checkable results:

- A metric panel that runs a grounding gap and three pairwise tests on seven metrics with the same captions. It shows that the blind share follows the zero point of each metric, so it cannot rank metrics.
- A controlled region study with six planned arms and five arms added later, each fixed in a commit before its training. The controls locate the box deficit in the token count.
- Three probes (object swap, geometry shuffle, unsupported objects) that test whether the trained models use what the metrics miss.

## 2. Background

**Caption metrics.** BLEU [@bleu] and METEOR [@meteor] count word matches against references. CIDEr-D weights n-grams by tf-idf over the references [@cider]. CLIPScore compares one image vector with one caption vector and needs no references [@clipscore]. BERTScore matches each token embedding to its closest reference token [@bertscore]. A sentence embedding model pools a sentence into one vector [@sbert]. We also used an NLI cross-encoder, which reads a reference and the caption together.

**Pairwise metric tests.** The CIDEr paper introduced PASCAL-50S, whose "HI" pairs compare a human caption with a caption of another image [@cider]. CLIPScore reports PASCAL-50S and FOIL accuracy [@clipscore]. FOIL swaps one noun by a rule [@foil]. ARO swaps relations and word order to test vision-language models [@aro]. Our three tests are changed-target versions of these. We swap the image instead of the caption. We take swapped captions from trained decoders, not from a word rule. We apply the ARO swap to caption metrics.

**Grid and region features.** Bottom-up attention fed detector region features to a caption decoder [@updown]. Later work showed that grid features can match region features for visual question answering [@gridfeat]. The relation network added box geometry to attention between detected objects [@relnet], and ORT applied that geometry to captioning [@ort]. Our box features come from RoIAlign [@maskrcnn] over frozen DINOv2 patch tokens [@dinov2], with boxes from a COCO Faster R-CNN [@fasterrcnn]. The detector chooses where to look. It does not supply the features.

**Unsupported objects.** CHAIR counts caption objects that the image annotations do not support [@chair]. Flickr8k has no object annotations, so our count uses the detector and the references as the support set.

## 3. Method

The unit of analysis is the image. The 200 confirmation images give every reported interval. Each image has five human references [@flickr8k].

### 3.1 Data split

1. **What ran.** We split the 8,000 Flickr8k images into train (6,000), validation (1,000), and test (1,000). Validation splits into search800, for epoch selection, and confirm200, for scores.
2. **Why.** The test images stay sealed for one final run that the team has not approved yet. The team inspected confirm200 during the midterm, so every result on it is exploratory.

### 3.2 Visual features

1. **View.** Each image goes through `Resize(256)` and `CenterCrop(224)`.
2. **Encoder.** Frozen DINOv2-base (`facebook/dinov2-base`, revision `f9e44c81`) gives a 16 x 16 patch grid. An average pool gives an 8 x 8 grid of cells.
3. **Detector.** Frozen torchvision `fasterrcnn_resnet50_fpn_v2` (COCO) keeps up to 16 boxes with a score of 0.3 or more. Over the 7,000 train and validation images, the median is 4 boxes per image (mean 6.19). 20 images have no box, and 799 reach the cap of 16.
4. **Box features.** RoIAlign over the 16 x 16 patch grid gives one 768-value feature per box (2 x 2 bins, averaged). Region 0 is always the whole view.
5. **Recorded.** `scripts/extract_regions.py` writes both caches with a provenance file: the cache hash, the dataset signature, and the encoder and detector state hashes. The trainers refuse a cache whose hash does not match.

Grid cells and box features are both means of DINOv2 patch tokens, so they share one feature space. Figure {fig1-pipeline} shows the pipeline.

![wide](fig1-pipeline) The pipeline. The frozen encoder gives patch features. Pooling gives cells or tiles. RoIAlign gives one feature per detected box. For the hybrid arm OC, the boxes only choose which cells stay fine.

### 3.3 Decoder arms

Every arm trains a decoder from scratch with cross-attention over its visual tokens. Table 1 lists the arms. Figure {fig2-study-design} shows the order in which we fixed them.

Table: The eleven decoder arms. "Fixed in" names the commit that fixed the design before training.

| Arm | Visual tokens | Relation block | Fixed in |
|---|---|---|---|
| P | 8 x 8 grid (64) | none | planned |
| C | 8 x 8 grid (64) | content attention | planned |
| G | 8 x 8 grid (64) | content attention + grid geometry bias | planned |
| BC | whole view + boxes | content attention | planned |
| BG | whole view + boxes | content attention + ORT box geometry | planned |
| BGK | whole view + boxes | as BG, + per-box class loss (weight 0.5) | planned |
| GR | whole view + 64 cells, each with its cell box | ORT geometry | 8112ca1 |
| GB | whole view + boxes + 64 cells | ORT geometry | 8112ca1 |
| GR4 | whole view + 4 tiles | ORT geometry | ce28c20 |
| GR16 | whole view + 16 tiles | ORT geometry | ce28c20 |
| OC | whole view + cells under the boxes + up to 4 background means | ORT geometry | 6eb8bb0 |

The ORT geometry term follows the ORT release [@ort]. It embeds log-scaled box offsets and size ratios as 64 sinusoid values, and a learned weight adds them to the attention logits. A unit test checks it against a line-by-line port of that code. A second test checks that the region decoder reproduces the grid decoder exactly when it receives the same grid.

OC gets four kinds of token. They are the whole view and every cell whose center lies in a detected box. Every cell in the box that joins the two top boxes is also kept. Each image quarter that has cells left gives one mean token. On confirm200, OC has 43 tokens per image on average (median 46, range 5 to 65). Figure {fig9-probe-sketch} sketches these tokens.

![wide](fig2-study-design) The eleven arms, grouped by when we fixed them. The planned arms were fixed before any score existed. Each later group was fixed in a commit before its training.

### 3.4 Training

1. **Settings.** Width 256, 2 layers, 4 heads, feed-forward 512, dropout 0.3. AdamW with learning rate 9e-4, weight decay 0.05, gradient clip 1.0, batch 128, 30 epochs.
2. **Seeds.** 17, 29, and 43 for every arm, so 33 runs in all.
3. **Selection.** The epoch with the lowest caption token loss on search800. Every run selected epoch 5, 6, or 7.
4. **Decoding.** Greedy decoding is primary for every contrast, because beam search adds a search effect. Three-beam decoding runs from the same weights and is reported as well.
5. **Why one learning rate.** An older default gave relation runs a different learning rate. We removed that difference so that only the visual tokens and the relation block change between arms.

### 3.5 Scoring and intervals

1. **Metrics.** Sentence and corpus BLEU-4, METEOR, CIDEr-D, CLIPScore (`openai/clip-vit-base-patch32`), BERTScore F1, sentence-embedding cosine (`all-MiniLM-L6-v2`), and NLI entailment (`cross-encoder/nli-deberta-v3-base`). One process scores every arm with the same scorer.
2. **Contrasts.** For each image, we averaged each arm over its three seeds. Then we resampled the 200 images 2,000 times, with the same images for both arms, and took the 95% percentile interval.
3. **Multiplicity.** The study reports 120 contrast intervals (15 contrasts, 4 metrics, 2 decoders) with no correction. About six of them can exclude zero by chance. An interval that contains zero is inconclusive.

### 3.6 Metric tests

1. **Grounding gap.** Each caption is scored on its own image and on five donor images, the fixed cyclic shifts 1, 37, 73, 109, and 151. The blind share is the donor score divided by the own score.
2. **Own-image test.** The share of donor comparisons in which the caption scores higher on its own image. 18 decoder runs (the six planned arms, three seeds) on 200 images.
3. **Object-swap test.** Probe N1 (section 3.7) makes each decoder write a new caption. The share of changed captions in which the original caption scores higher on the own image. 197 images gave at least one changed caption.
4. **Role-swap test.** A rule swaps the two people or animals in a validation reference. For example, "a man chases a dog" becomes "a dog chases a man". It fires only when the words between the two entities hold a verb and no "and", "or", or "with". This gave 199 pairs from 94 images. Reference metrics score against the other four references. CLIPScore scores against the image.

Ties count one half in every test. A value of 0.5 means that the metric cannot see the change. These tests do not depend on the scale or the zero point of a metric, which is why we use them to compare metrics.

### 3.7 Probes

The probes change inputs, not weights. Their code was committed before the full results existed (commit `7e53570`).

1. **N1, object swap.** The target is the top-scoring box of each image. A donor image with another top-box class gives its top-box content. Box arms get the donor feature in the target region. Grid and cell arms get the donor content, resampled with RoIAlign, in the cells under the target box. We count how often the caption adopts the donor class word.
2. **N2, geometry shuffle.** On images with two or more boxes, the geometry term gets the positions of other regions. The features stay. Arms without a geometry term must not change, and the script stops if they do.
3. **N3, unsupported objects.** A caption object class is unsupported when neither the detector nor any reference names it [@chair]. Each human reference, scored against the other four, gives the floor of this count.

![wide](fig9-probe-sketch) What probe N1, the hybrid arm OC, and probe N2 change, drawn on one 8 x 8 grid. The cell sets are schematic.

## 4. Results

All numbers come from the 200 confirmation images. Table 2 gives the scores, and Figure {fig6-contrasts} gives the main contrasts.

### 4.1 The metric panel

Figure {fig3-blind-share} shows the blind share. CIDEr-D keeps 0.08 of its score on donor images, METEOR 0.43, and CLIPScore 0.61. The order was the same for every decoder and for both BLIP models. This order does not rank the metrics. CLIPScore keeps 61% of its score on other images, but it prefers the own image in 0.973 of comparisons. NLI keeps 8% and prefers the own image in only 0.897.

![](fig3-blind-share) Blind share: the score on donor images divided by the score on the own image. It follows the zero point of each metric.

Figure {fig4-metric-panel} shows the three pairwise tests. No metric wins all three. CLIPScore and the sentence embedding compare one vector per sentence. They do best on the own image (0.973, 0.970) and the object swap (0.812, 0.814). They do worst on the role swap (0.693, 0.744). BERTScore does best on the role swap, 0.920 [0.872, 0.956]. Its interval does not overlap the CLIPScore interval [0.612, 0.770].

![](fig4-metric-panel) The share of pairs in which each metric prefers the grounded side. 0.5 means blind. Own image and object swap: 18 decoder runs on 200 images. Role swap: 199 reference pairs from 94 images.

Both single-vector scores use attention inside their encoders. They lose word order when they pool each sentence into one vector. BERTScore keeps one vector per word, and the n-gram metrics keep word sequences. The NLI cross-encoder reads both sentences together. It beats the single-vector scores on the role swap (0.834), but not BERTScore or CIDEr-D (0.847).

### 4.2 Scores and planned contrasts

Table: Caption scores under greedy decoding, mean ± seed standard deviation over three seeds. BLIP rows are released models without Flickr8k training, so they are reference points.

| System | CIDEr-D | METEOR | CLIPScore | BLEU-4 |
|---|---|---|---|---|
| P | 0.718 ± 0.011 | 0.435 ± 0.006 | 0.739 ± 0.004 | 0.272 ± 0.017 |
| C | 0.720 ± 0.026 | 0.427 ± 0.010 | 0.731 ± 0.005 | 0.275 ± 0.012 |
| G | 0.719 ± 0.036 | 0.430 ± 0.002 | 0.736 ± 0.009 | 0.275 ± 0.009 |
| BC | 0.637 ± 0.006 | 0.415 ± 0.013 | 0.712 ± 0.008 | 0.243 ± 0.005 |
| BG | 0.639 ± 0.036 | 0.417 ± 0.011 | 0.719 ± 0.007 | 0.250 ± 0.016 |
| BGK | 0.648 ± 0.015 | 0.412 ± 0.002 | 0.713 ± 0.006 | 0.243 ± 0.004 |
| GR | 0.684 ± 0.030 | 0.427 ± 0.003 | 0.731 ± 0.005 | 0.261 ± 0.009 |
| GB | 0.712 ± 0.017 | 0.436 ± 0.003 | 0.731 ± 0.006 | 0.275 ± 0.008 |
| GR4 | 0.607 ± 0.023 | 0.412 ± 0.008 | 0.711 ± 0.010 | 0.233 ± 0.019 |
| GR16 | 0.649 ± 0.013 | 0.418 ± 0.004 | 0.722 ± 0.004 | 0.246 ± 0.008 |
| OC | 0.682 ± 0.029 | 0.430 ± 0.009 | 0.733 ± 0.007 | 0.265 ± 0.016 |
| BLIP base | 0.551 | 0.358 | 0.720 | 0.229 |
| BLIP large | 0.703 | 0.467 | 0.756 | 0.205 |

Boxes scored below grid cells. BC − C was −0.084 [−0.127, −0.041] in CIDEr-D, and BG − G was −0.080 [−0.130, −0.032]. The deficit held for all four metrics, all three seeds, and both decoders. It was the one consistent result of the planned contrasts.

Four planned contrasts gave no reliable CIDEr-D change under greedy decoding. They are C − P, G − C, BG − BC (ORT box geometry), and BGK − BG (per-box class loss). Under beam search, grid geometry gave G − C = +0.039 [+0.010, +0.065]. The per-box head agreed with the detector on 78.6% of 1,278 boxes, against 51.6% for always "person". The loss did not change the captions.

![](fig6-contrasts) Main contrasts in CIDEr-D under greedy decoding, with 95% image-bootstrap intervals. A filled dot marks an interval that excludes zero.

### 4.3 Locating the box deficit

A post hoc check found the deficit for images with 0 to 2, 3 to 6, and 7 to 16 boxes. Box and grid arms named the scene words of the references equally often (0.50 to 0.52). Two candidates remained: box arms see fewer tokens, and they had a higher token loss on search800 (2.72 against 2.67). We fixed the control arms GR and GB to test the first candidate.

The 64 cells added back to the boxes recovered nearly all of the deficit. GB − BG was +0.074 [+0.029, +0.118], against a deficit of 0.080. Adding boxes to the cells gave no reliable change (GB − GR = +0.028 [−0.008, +0.064]). GR − G was −0.035 [−0.069, −0.002]. We had predicted no change there. One seed gives −0.110, and the other two give +0.008 and −0.002.

The tile arms then separated the token count from the choice of regions. Figure {fig5-token-ladder} shows the result. Greedy CIDEr-D rose from 0.607 (4 tiles) to 0.649 (16 tiles) to 0.684 (64 cells), and GR4 − GR was −0.077 [−0.130, −0.027]. BG, with 7.4 tokens on average, scored 0.639, between 4 and 16 tiles. Under beam search, BG beat 4 tiles (GR4 − BG = −0.058 [−0.102, −0.017]).

![wide](fig5-token-ladder) CIDEr-D against visual tokens per image. Uniform tiles (blue), detected boxes (orange), and the hybrid arm (aqua). Error bars give the seed standard deviation.

We had predicted that GR16 − GR would show no change. That prediction failed. Under beam search, GR16 − GR was −0.048 [−0.090, −0.010] in CIDEr-D, and every seed gave a lower score. So 16 tiles also cost. The box deficit is mostly a token-count effect. Detected boxes are not worse than fixed tiles of a similar count. They add nothing on top of the dense grid.

### 4.4 The hybrid arm OC

A post hoc check, with no training, asked where fine detail matters (Figure {fig8-detail-check}). In the trained G and GR runs, averaging the background cells within each quarter gave no reliable change (GR +0.001 [−0.019, +0.021]). Averaging the object cells cost 0.069 for both arms. The object edit touched more cells (36 against 28 on average), so this check does not measure the value of object detail.

![](fig8-detail-check) Change in CIDEr-D when cells are replaced by their mean within each image quarter, in trained runs. Bars give the mean over seeds. Lines give the 95% interval.

That check motivated OC. OC scored 0.682 with 43 tokens on average. GR scored 0.684 with 65. OC − GR was −0.002 [−0.043, +0.035], with no reliable change on any metric under greedy decoding. We fixed a claim rule before training. The claim "at most 0.04 lower" holds only if the lower end of this interval is above −0.04. The lower end was −0.043, so that claim does not hold. OC beat BG on METEOR (+0.013 [+0.001, +0.026]) and CLIPScore (+0.014 [+0.007, +0.020]), and its CIDEr-D gain over BG touched zero (+0.043 [−0.000, +0.086]).

OC saves visual tokens, not compute, in our code. Each image pads to 69 slots, so the decoder does the same work as GR, and the detector must also run. An OC run took about 570 seconds with three runs at once. A GR run took 300 to 340 seconds with two at once.

### 4.5 Do the models use what the metrics miss?

**N1, object swap.** We predicted that box arms would follow a swapped object more often. The opposite held. Grid arms adopted the donor word in 63% to 65% of captions, box arms in 39% to 40% (difference −0.252 [−0.310, −0.200]). The control arms explain this (Figure {fig7-swap-response}). GR4 adopted the donor word in 0.390 of captions, as the box arms did, and GR in 0.626. The whole-view token is not the cause, because GR has one and responds like G. GB takes its object words from the cells. After a cell-only edit it adopted the donor word in 55% of captions. After a box-only edit it did so in 3%.

![](fig7-swap-response) Share of captions that name the swapped-in object (probe N1, top box), against visual tokens per image.

**N2, geometry shuffle.** Wrong boxes in the geometry term changed 18% of BG captions, 23% of BGK captions, and 30% of OC captions. Wrong cells changed 7% of G captions. Arms without a geometry term changed 0%. No metric changed reliably for any arm except GB, whose CIDEr-D changed by −0.017 [−0.035, −0.001]. The models use box geometry, and the four main metrics do not register that use.

**N3, unsupported objects.** The study arms named an unsupported object in 4% to 7% of captions. The tile arms did so in 6.8% to 8.5%. Human references gave 2%, BLIP base 6%, and BLIP large 17%. In all 68 caption files, captions with an unsupported object had a smaller CIDEr-D grounding gap.

## 5. Threats to validity

- **Seen images.** The team inspected confirm200 before this study. Choices made after seeing those images can fit them. The sealed test run would remove this threat. It has not run.
- **Post hoc arms.** The first results motivated the control arms, the tile arms, the background check, and OC. We fixed each design and its predictions in a commit before its training, but the choice of what to test came after the scores.
- **Multiplicity.** 120 intervals with no correction can give about six false exclusions of zero. The box deficit holds across metrics, seeds, and decoders, so it does not rest on one interval. Single intervals that only just exclude zero, such as GR − G, are weak.
- **Seed count.** Three seeds per arm are few. GR − G depends mostly on one seed.
- **Pretraining overlap.** DINOv2, the detector, CLIP, and the sentence-embedding model saw web data of unknown overlap with Flickr8k. COCO and Flickr8k both come from Flickr.
- **Probe edits.** N1 gives grid arms a larger edit than box arms. On seed 17, the top box covered 22.5 of 64 cells on average. The background check edits more object cells than background cells. Both edits give the models inputs that they did not see in training.
- **Role-swap rule.** Some swapped sentences mean almost the same thing, and some read as odd without the image. Both kinds affect every metric.

## 6. Limitations

- Pairwise preference is not human judgment. No claim here is about human-rated grounding. The two-rater forms for that check exist but have not run.
- The tile arms test the token count with uniform tiles only. They do not test other box sizes or other detectors.
- OC saves tokens, not compute, in our code. A saving needs code that does not pad and a setting where each token has a cost.
- One encoder, one recipe, and 6,000 training images. A larger decoder or another encoder may change the ranking of arms.
- Local runs used one RTX 5070 with PyTorch `2.12.0.dev20260407+cu128`. Our earlier cloud runs used other versions, so we do not mix the two in one comparison.

## 7. What is new and what is not

Three parts are new in this project. The panel joins the grounding gap and three pairwise tests on the same metrics and captions. It shows that the blind share cannot rank metrics. The control arms locate the box deficit in the token count. OC is a token saving built from known parts, not a method with a shown benefit. We copied, and cite, the pairwise test designs [@cider; @foil; @aro], ORT geometry [@ort], CHAIR-style counting [@chair], and the BLIP baselines [@blip].

## 8. Conclusion

On these 200 images, no single metric checks both whether a caption fits its image and whether it keeps who does what. A report should pair one single-vector score, such as CLIPScore, with a word-level score, such as BERTScore. Detected boxes did not beat grid cells under a fixed budget. Their deficit followed the number of visual tokens, and boxes add nothing on top of a dense grid. Both results are exploratory until the sealed test run.

## Reproducibility

The repository holds the code, the result files, and the scripts that made every table and figure. `scripts/run_region_study.py` trains and scores the arms. `scripts/metric_panel.py` and `scripts/role_swap_check.py` run the metric tests. `scripts/make_final_figures.py` draws the figures from `results/` and computes nothing new. Flickr8k images and captions are not in the repository.

## References

- [@flickr8k] M. Hodosh, P. Young, and J. Hockenmaier. Framing image description as a ranking task: data, models and evaluation metrics. Journal of Artificial Intelligence Research 47, 2013. doi:10.1613/jair.3994.
- [@bleu] K. Papineni, S. Roukos, T. Ward, and W.-J. Zhu. BLEU: a method for automatic evaluation of machine translation. ACL 2002. doi:10.3115/1073083.1073135.
- [@meteor] S. Banerjee and A. Lavie. METEOR: an automatic metric for MT evaluation with improved correlation with human judgments. ACL Workshop on Evaluation Measures, 2005. aclanthology.org/W05-0909.
- [@cider] R. Vedantam, C. L. Zitnick, and D. Parikh. CIDEr: consensus-based image description evaluation. CVPR 2015.
- [@clipscore] J. Hessel, A. Holtzman, M. Forbes, R. Le Bras, and Y. Choi. CLIPScore: a reference-free evaluation metric for image captioning. EMNLP 2021. arXiv:2104.08718.
- [@bertscore] T. Zhang, V. Kishore, F. Wu, K. Q. Weinberger, and Y. Artzi. BERTScore: evaluating text generation with BERT. ICLR 2020. arXiv:1904.09675.
- [@sbert] N. Reimers and I. Gurevych. Sentence-BERT: sentence embeddings using Siamese BERT-networks. EMNLP 2019. arXiv:1908.10084.
- [@foil] R. Shekhar, S. Pezzelle, Y. Klimovich, A. Herbelot, M. Nabi, E. Sangineto, and R. Bernardi. FOIL it! Find one mismatch between image and language caption. ACL 2017. arXiv:1705.01359.
- [@aro] M. Yuksekgonul, F. Bianchi, P. Kalluri, D. Jurafsky, and J. Zou. When and why vision-language models behave like bags-of-words, and what to do about it? ICLR 2023. arXiv:2210.01936.
- [@updown] P. Anderson, X. He, C. Buehler, D. Teney, M. Johnson, S. Gould, and L. Zhang. Bottom-up and top-down attention for image captioning and visual question answering. CVPR 2018. arXiv:1707.07998.
- [@gridfeat] H. Jiang, I. Misra, M. Rohrbach, E. Learned-Miller, and X. Chen. In defense of grid features for visual question answering. CVPR 2020. arXiv:2001.03615.
- [@relnet] H. Hu, J. Gu, Z. Zhang, J. Dai, and Y. Wei. Relation networks for object detection. CVPR 2018. arXiv:1711.11575.
- [@ort] S. Herdade, A. Kappeler, K. Boakye, and J. Soares. Image captioning: transforming objects into words. NeurIPS 2019. arXiv:1906.05963.
- [@maskrcnn] K. He, G. Gkioxari, P. Dollár, and R. Girshick. Mask R-CNN. ICCV 2017. arXiv:1703.06870.
- [@dinov2] M. Oquab, T. Darcet, T. Moutakanni, H. Vo, M. Szafraniec, et al. DINOv2: learning robust visual features without supervision. arXiv:2304.07193, 2023.
- [@fasterrcnn] S. Ren, K. He, R. Girshick, and J. Sun. Faster R-CNN: towards real-time object detection with region proposal networks. NeurIPS 2015. arXiv:1506.01497.
- [@chair] A. Rohrbach, L. A. Hendricks, K. Burns, T. Darrell, and K. Saenko. Object hallucination in image captioning. EMNLP 2018. doi:10.18653/v1/D18-1437.
- [@blip] J. Li, D. Li, C. Xiong, and S. Hoi. BLIP: bootstrapping language-image pre-training for unified vision-language understanding and generation. ICML 2022.
