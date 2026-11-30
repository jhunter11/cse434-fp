# Audit plan: novelty and efficiency

Written November 30, 2026. Owner: Jack. Status: plan. Section 2 records the efficiency facts measured today. The novelty classes in section 1 are first judgments, and the literature check in section 4 must confirm them.

## The rule

Research means a new combination of known parts, or a partial addition to a known method. A copy with a changed target is not a contribution. Examples of a changed target are a new dataset, a new encoder, or a new setting. Such a copy is still useful as a baseline, and the report must call it a baseline.

Each component gets one class:

| Class | Meaning | What the report may say |
|---|---|---|
| Baseline | A known method, used as published | "We use X [ref]" |
| Changed-target copy | A known method on a new dataset, encoder, or setting | "We apply X [ref] to Y". No contribution claim. |
| Combination | Known parts joined in a way the literature check does not find | "We combine X and Y". The claim needs a negative literature check. |
| Partial addition | A known method plus one new part that changes what it measures or does | "We extend X with Z". The claim needs a negative check and evidence that Z matters. |
| Question | A controlled comparison that the literature does not answer for this setting | "We test whether X helps under Y". No method claim. |

## 1. Novelty map

The "Source" column says whether a citation appears in the verified Neon source packets (`packet`) or still needs a check (`check`).

| Component | Closest prior work | What we changed | Class (first judgment) | Decision |
|---|---|---|---|---|
| Released BLIP base and large, fine-tuned BLIP base | BLIP, Li et al. 2022 (packet) | Flickr8k as the target | Baseline | Keep as reference rows |
| BLEU-4, METEOR, CIDEr-D, CLIPScore | Papineni 2002, Banerjee 2005, Vedantam 2015, Hessel 2021 (packet) | WordPunct tokens instead of COCO PTB | Baseline | Keep. State the protocol difference |
| Plain decoder on a frozen grid | Show, Attend and Tell (packet), Transformer captioners | Frozen DINOv2, small decoder from scratch | Changed-target copy | Keep as arm P |
| Encoder sweep (ResNet18, MobileNetV3, ConvNeXt, DINOv2) | DINOv2 transfer results (packet), grid-feature study, Jiang 2020 (check) | Five encoders | Changed-target copy | Report as context only. Do not extend |
| Beam search | Standard decoding | None | Baseline | Keep. Report greedy and beam |
| Grid geometry bias (midterm "relation", arm G) | Hu 2018 and ORT 2019 (packet), relative position bias (check) | Applied to equal grid cells, so it reduces to a relative position bias | Changed-target copy | Keep as arm G. No mechanism claim |
| Token-gated CNN routing ("hybrid") | SCA-CNN, CondConv, Dynamic Convolution (packet) | Decoder tokens mix depthwise score maps, and the model adds the mix to the cross-attention logits | Combination, with no measured gain | Report as a tried mechanism. Do not claim |
| Coverage | Tu 2016, Show, Attend and Tell (packet) | Parallel two-pass approximation | Changed-target copy | Drop from the final report |
| Grounding gap and blind share (own image against donor images, with cyclic, nearest, and farthest donors) | Image-swap controls in metric learning and VQA "blind" baselines (check), CLIPScore and CHAIR analyses (packet). The Part 2 audit found no identical published diagnostic, but that audit did not cover every paper | Applies a donor control to reference-based caption metrics, to measure the score a caption earns without its own image | Partial addition (strongest candidate) | Main contribution candidate. First pass in section 4a. Needs a full read |
| Qwen3-VL-2B judge pilot | FLEUR, BIRCH, CLAIR (packet) | A small local judge, not calibrated | Changed-target copy | Appendix only, labeled exploratory |
| Boxes with RoIAlign on DINOv2 patches (arm BC) | Up-Down region features (check), grid versus region features, Jiang 2020 (check) | Box features come from a frozen self-supervised ViT, not from the detector | Combination, weak (section 4a) | Arm of the region study. Cite Patch-ioner and region-based DINOv2 pooling |
| ORT box geometry (arm BG) | Object Relation Transformer, Herdade 2019 (packet) | Frozen self-supervised features, 6,000 training images, small decoder | Changed-target copy, on purpose | A baseline inside the study. No mechanism claim |
| Per-box detector-class loss (arm BGK) | Detector class and attribute pretraining in Up-Down, object tags in OSCAR (check) | Distills detector classes into the caption decoder's region tokens as a second loss | Partial addition, weak | Claim only if BGK beats BG, and then as a small extension |
| Matched P, C, G, BC, BG, BGK comparison | Part 1 review, ORT ablations (packet) | One encoder, one recipe, one scorer: grid against boxes, with geometry on and off | Question | Report as a controlled question, not a method |

Summary: the strongest contribution candidate is the grounding gap, because it is a partial addition to standard metrics. The region study is a controlled question. Most of its parts are copies. That is acceptable only when the report says so. The additions in section 3 turn the region study into a partial addition. They join the grounding gap to the box tokens.

## 2. Efficiency audit

| Item | Evidence | Cost | Fix | When |
|---|---|---|---|---|
| Extraction batch overflowed GPU memory | Batch 16 used 11.9 of 12.2 GB and ran at 1.4 images per second. Batch 4 used 5.7 GB and ran at about 20 images per second | 80 minutes became 6 minutes | Default batch size is now 4 (done) | Done |
| Training runs 30 epochs, but the best epoch comes early | November 13 local DINOv2 runs: best epochs 7, 6, 5 of 30, at about 4 seconds per epoch | About 80% of training epochs come after the selected one | Keep 30 epochs for this study, because the study fixed the recipe. Use early stopping with patience 5 for new studies | After the region study |
| Training on one GPU process at a time | GPU use is low for these small models | About 3 times the wall time | Run 3 processes at once (`run_region_study.py --parallel 3`) | Done |
| The scorer computes CLIPScore 6 times per caption file | `grounding_gap.py` calls `evaluate` for the own image and for 5 shifts. Each call reloads CLIP and embeds the same 200 images and the same captions again | About 5/6 of CLIP time, and 6 model loads | Done November 30. One CLIP cache per run embeds each image path and each caption once. On BLIP base and one DINOv2 decoder (200 images), the largest per-image CLIPScore difference against the old code was 1.5e-7. The largest difference in any summary value or interval was 1.2e-6. CIDEr-D and BLEU were identical. Wall time fell from 52 s to 33 s | Done |
| Features move from CPU to GPU every batch | The grid batch is 128 x 768 x 64 values. The whole cache (1.4 GB) fits on the GPU | Small. It may limit speed | Load the cache onto the GPU once | Optional |
| Duplicated training code | `region_data.fit_region_condition` repeats `experiment.fit_condition`. `train_region_decoder.py` repeats the caption-writing block of `train_decoder.py` | Two code paths to maintain and check | Move the shared steps into one function, after the runs finish, so the code does not change during a run | Dec 2 to 3 |
| Decoding recomputes the whole prefix at each step | `Captioner.generate` calls the full forward pass for every new token | Small for 200 or 1,000 images | No change before the deadline | Not needed |
| Duplicated cloud and local improvement runs | 30 cloud and 30 local decoder files. Cloud scores do not match the local checkpoints, so no joint result exists | One full study of compute without a usable joint result | Run one study per pinned commit in one place, with a run manifest (Part 3) | Policy from now |
| Encoder sweep | 5 encoders x 3 seeds x 2 decoders. A stronger encoder gives better scores, as we expected | Compute and report space spent on a changed-target copy | No further encoder sweeps | Policy from now |

## 3. Proposed additions (new combinations)

These additions reuse trained models and existing tools. They need inference only.

**N1. Object-level grounding gap.** Replace the feature of one detected box. Use a box of a different class from a donor image, and keep everything else. Then measure three things:
- Does the caption change?
- Does the original class word drop out?
- Does the donor class word appear?

 Do the same for the grid arms by replacing the grid cells that the box covers. This joins the image-level grounding gap to object tokens.
- Prediction: arms with box tokens change the object word more often than grid arms.
- Null: no difference.
- Cost: minutes on the trained checkpoints.

**N2. Geometry falsification.** At inference, permute the box coordinates among the regions of BG and BGK, and keep the features. If the captions and scores do not change, the trained model does not use box geometry. Run the same test on G with permuted cell coordinates.
- Prediction: the scores of BG fall more than those of G.
- Cost: minutes.

**N3. Detector-based hallucination proxy.** Map each caption's object nouns to COCO classes with a fixed synonym list, as CHAIR does. Count a noun as unsupported when neither the detector nor any reference mentions it. Correlate that rate per image with the per-image grounding gap. This joins CHAIR-style counting to the donor control. The proxy uses detector labels, not human labels, so it is a diagnostic, not a ground truth.
- Cost: a few hours to write and check the synonym list.

**N4. Human binding probes (Part 1 review).** Two raters label role, spatial, and attribute bindings on development images. Without these labels, no result can claim better binding.

## 4. Literature check (brief for a future Neon Deep Research run)

Repository: https://github.com/jhunter11/cse434-fp, branch `final-relational-boxes`. Read `docs/region-study.md`, this file, `src/captionbench/custom/regions.py`, and `scripts/grounding_gap.py`.

Find the closest published work through November 2026 for each "check" row of section 1. Do the same for N1, N2, and N3. Report these items for each:

1. The paper, its date, and its URL or DOI, with the access level (full text or abstract).
2. Its mechanism, data, and training.
3. Whether it already does what the CaptionBench row does. Answer yes, partly, or no, and give the exact difference.
4. A class from the rule table, with the reason.

Priority questions:

- Has a paper scored caption metrics against the references and pixels of other images? The aim is to measure the part of a score that does not need the image. Include donor rules such as nearest and farthest.
- Has a paper pooled frozen self-supervised ViT patch features (DINO or DINOv2) inside detector boxes as caption region features?
- Has a paper swapped single region features across images to test object grounding in a caption decoder (N1)?
- Has a paper permuted box coordinates at inference to test whether a geometry-aware captioner uses geometry (N2)?

Do not invent citations or access. Mark abstract-only reads.

### 4a. First pass, November 30 (web search, abstract level)

We ran eight web searches on November 30. We read search summaries and abstracts only, not full papers. A full read can change each answer. The "Answer" column uses the brief's scale: yes, partly, or no.

| Row | Closest work found | Access | Answer | Exact difference | Class now |
|---|---|---|---|---|---|
| Grounding gap | Flow-CLIP (arXiv 2610.21937) gives every candidate one replacement image as a control for image-text matching. "Real Images, Worse Judgments" (arXiv 2605.27315) uses mismatched images as a control in a rating study. Ahmadi and Agrawal 2023 (arXiv 2305.14998) shuffle caption words, not images | Abstract | Partly | Both controls replace the image. Neither scores reference-based caption metrics (BLEU, METEOR, CIDEr-D) against the references of donor images, and neither reports a per-model blind share | Partial addition (stands, with these citations) |
| Boxes on DINOv2 patches (BC) | Patch-ioner (arXiv 2510.02898) pools DINOv2-family patch features under a region for zero-shot region captioning. Shlapentokh-Rothman et al., CVPR 2024, mask-pool DINOv2 features into region representations | Abstract | Partly | Pooling frozen DINOv2 patches inside a region is published. We found no paper that feeds detector-box RoIAlign features of DINOv2 to a whole-image caption decoder with ORT geometry | Combination, weak (downgraded from "modest") |
| N1 object swap | "See or Guess" (arXiv 2408.16809) masks the pixels of an entity box to make counterfactual captions for training. VC R-CNN (CVPR 2020) borrows objects from other images to train region features. A NeurIPS 2020 grounding paper damages the features of selected proposals | Abstract | Partly | Those works edit pixels or train with the edit. N1 swaps one class's region features for another class at inference only, measures word drop and word adoption, and compares grid tokens with box tokens | Partial addition (probe) |
| N2 box permutation | ORT (Herdade 2019) ablates geometry by removing it. The search found no run that permutes box coordinates at inference | Abstract and search | No | N2 keeps the trained geometry weights and gives them wrong boxes | Question (probe). Permutation tests are common in interpretability, so we claim no method |
| N3 hallucination proxy | CHAIR (Rohrbach 2018) uses human COCO segmentations and reference captions. It reports that one source alone gives wrong rates. OpenCHAIR relaxes the COCO label list | Abstract | Partly | N3 uses detector labels plus references on Flickr8k, adds a reference noise floor, and relates the rate to the per-image grounding gap | Changed-target copy (the rate) plus partial addition (the link to the grounding gap) |

### 4b. Full reads, November 30

| Paper | Read | Finding | Effect on our claims |
|---|---|---|---|
| "Do learned image captioning metrics generalize?" (arXiv 2611.30488) | HTML, about 60% verbatim and the rest as a summary | It audits duplicated samples in human-judgment benchmarks. Its "unseen image" group keeps its own images and references. It reports Kendall tau for learned metrics, not a score share on other images | No overlap with the grounding gap |
| CLIPScore (Hessel et al., EMNLP 2021) | Full PDF text (local copy) | No mismatched-image control. It reports PASCAL-50S "HI" accuracy and FOIL accuracy | See the two rows below |
| PASCAL-50S "HI" pairs (Vedantam et al., CVPR 2015, CIDEr paper) | Known from the CIDEr paper. Its HI definition was not reread here | HI asks whether a metric prefers the correct human caption over a human caption of another image | The mirror of our control: HI swaps the caption, and we swap the image and its references. Pairwise "own image preferred" accuracy is therefore not new. The new parts are the score share that remains, per model, on model captions, with donor rules |
| FOIL (Shekhar et al., ACL 2017), as used by CLIPScore | Abstract level | A rule swaps one noun in a reference caption, and the test asks whether the metric prefers the original | Our object-swap preference is FOIL-style accuracy. The difference: our swapped captions come from trained decoders after a feature swap, not from a word rule |

Class after the full reads: the grounding gap stays a partial addition, but only for the share of a score that a caption keeps on other images. The own-image preference and the object-swap preference in the metric panel are changed-target copies of HI and FOIL accuracy. The report must cite both.

## 5. Next steps and dates

| Date | Step | Done means |
|---|---|---|
| Nov 30 | Finish extraction, the 18 region runs, scoring, and analysis. Push the aggregate results | `results/region-study/` on GitHub with per-seed tables and contrasts |
| Nov 30 | N1 and N2 code (`src/captionbench/custom/probes.py`, `scripts/region_probes.py`) and N3 code (`src/captionbench/coco_words.py`, `scripts/hallucination_proxy.py`), with tests. N3 on released BLIP base and large | Done |
| Nov 30 or Dec 1 | N2 and N1 on the trained checkpoints, N3 on the region arms | Two small tables, labeled exploratory |
| Dec 1 or 3 | Eight-minute presentation from saved evidence, the region results, and the novelty map | Slides with the claim limits of `docs/region-study.md` |
| Dec 2 to 3 | Remove duplicated training code. Rerun the tests | Tests pass, and the captions equal the earlier captions |
| Dec 2 to 6 | Literature check (section 4), by Neon or by the team | Each "check" row has a class with a source |
| Dec 4 to 8 | Human binding probes (N4) and the hallucination proxy (N3) | Two-rater labels with agreement before adjudication |
| Dec 8 to 9 | Freeze the protocol, then one sealed test1000 run, after the owner's approval | One run, with hashes, and no tuning after it |
| Dec 11 | Report, four to six pages | Each claim has a class from section 1 and evidence |
