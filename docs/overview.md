# CaptionBench in plain language: start here

This page explains the whole project in one place. It is for a reader with no access to the code or the data.
It suits a person who is new to the project. It also suits an AI assistant that will talk about the project.
Every number on this page comes from a file in `results/`. The file name is next to each number.
Status: December 1, 2026, after the final class talk.

## The project in five sentences

1. An image captioner reads a photo and writes one sentence about it.
2. People compare captioners with automatic scores (metrics), so we tested whether those metrics notice a wrong caption.
3. Each metric we tested misses one kind of mistake much more often than the other kinds.
4. A simple sum of two metrics, CLIPScore and BERTScore, had the highest score on its worst test. This held on the development images and on the sealed test images.
5. We also tested two ways for the decoder to read the photo: a grid of patches, or a list of detected objects. The grid won, mostly because it gives the model more pieces to read.

The thread of the class talk was: "A better model is useless if your metric can't see the difference."

## How a captioner works

A captioner has two parts.

- **Encoder.** A pretrained vision model turns the photo into vectors. We used DINOv2-base, a vision transformer from Meta, and we kept it frozen. It cuts a 224 by 224 crop into a 16 by 16 grid of patches. An average pool shrinks the grid to 8 by 8. Each of the 64 cells becomes one vector of 768 numbers.
- **Decoder.** A small transformer that we trained from zero on Flickr8k. It writes the caption one word at a time. At each step it reads the words it already wrote and, through cross-attention, the 64 image vectors. The decoder has width 256, 2 layers, and 4 attention heads.

The encoder is the pretrained part. The decoder is the part we add and train. Details: `docs/region-study.md`, section "Pipeline".

**Data.** Flickr8k: about 8,000 photos, each with 5 human captions. The repository does not hold the photos or the captions, because the photo owners keep the copyright (`docs/data.md`).

## Part 1: do caption metrics notice a wrong caption?

### The three tests

Each test gives a metric two texts for the same photo, one right and one wrong.
The result is the share of pairs where the metric gives the right text the higher score.
100% means the metric always prefers the right text. 50% is a coin flip: the metric cannot see the difference.

| Test | Right text | Wrong text |
|---|---|---|
| Wrong image | A caption on its own photo | The same caption on another photo |
| Wrong object | The model's caption | The model's caption after we swap the features of the main object for another object's features |
| Swapped roles | A human caption, for example "a man chases a dog" | The same caption with the two people or animals swapped: "a dog chases a man" |

The role-swap test is the swap test of the ARO benchmark (Yuksekgonul et al., 2023), applied to caption metrics.

### Results on the development images

Source: `results/metric-panel/metric-panel.json`, `role-swap.json`, `fusion.json`. Rounded to whole percent.

| Metric | Wrong image | Wrong object | Swapped roles | Worst of the three |
|---|---|---|---|---|
| CLIPScore | 97 | 81 | 69 | 69 |
| Sentence meaning (SBERT) | 97 | 81 | 74 | 74 |
| RefCLIPScore | 98 | 82 | 71 | 71 |
| Word overlap (CIDEr-D) | 94 | 72 | 85 | 72 |
| BERTScore | 92 | 75 | 92 | 75 |
| Ours: CLIPScore + BERTScore | 97 | 82 | 89 | 82 |

`docs/metric-study.md` also reports BLEU-4, METEOR and an NLI entailment model. Of those, NLI has the best worst case (77%).

### Why the metrics fail on different tests

The metrics fall into two groups.

- **One vector per sentence** (CLIPScore, sentence meaning, RefCLIPScore). The metric squeezes the whole caption into one vector. A different object changes the meaning of the sentence, so the vector moves a lot. But "a man chases a dog" and "a dog chases a man" have the same words. So their two vectors are almost the same. These metrics do well on wrong images and wrong objects and badly on swapped roles.
- **Word by word** (CIDEr-D, BERTScore). The metric compares the caption with human captions one word or word group at a time. So word order counts. But one changed object word is a small part of the sentence. These metrics do well on swapped roles and less well on wrong objects.

This explanation is our reading of the pattern. We did not run a separate test of it.

### Our combined metric

The combined metric (called F in the files) is the sum of the z-scores of CLIPScore and BERTScore F1.
Each half covers the weak test of the other half.
On a role swap, CLIPScore drops by 0.014 on average (0.15 standard deviations). BERTScore drops by 0.053 (0.41 standard deviations), so the BERTScore half decides.
On a wrong object, CLIPScore drops by 0.147 (1.6 standard deviations) and carries the sum.

### The sealed test

The 1,000 Flickr8k test images stayed sealed until the end. We scored them one time, with predictions written before the run (`docs/stage4-sealed.md`).
Source: `results/metric-panel/sealed/fusion-test.json` and `metric-panel-test.json`.

- The combined metric had the highest worst case: 83%. Next: BERTScore 76%, CLIPScore 66%, RefCLIPScore 65%.
- The primary prediction (P1, the combined metric has the highest worst case of nine scores) held.

### Limits that belong next to the result

- We chose the "worst of the three tests" rule after we saw the development numbers. The sealed test confirmed it one time, but the rule itself is post hoc.
- The combined metric missed our own target of "within 2 points of the best metric on every test". On swapped roles it got 89% against BERTScore's 92% (development) and 83% against 89% (sealed).
- The sealed role-swap test has 159 pairs from 93 images, so its intervals are wide.
- We also ran a rewording check (`results/metric-panel/sealed/paraphrase.json`). The passive rewording "a dog is chased by a man" keeps the meaning. The combined metric prefers it over the role swap in only 52.3% of 109 pairs. So the role-swap test partly measures word order, not only meaning.
- About 11% of the automatic role swaps are not grammatical. Without them the results barely change (`docs/role-swap-grammar.md`).
- We did not measure agreement with human ratings (Flickr8k-Expert). All rated images are in the sealed test set, and that step is paused for a team decision.

## Part 2: should the decoder read a grid or a list of objects?

We trained 11 decoder designs ("arms"), each with 3 random seeds, on the same frozen DINOv2 features (`docs/region-study.md`).

- **Grid arms** read the 64 grid cells.
- **Box arms** read up to 16 object boxes from a Faster R-CNN detector. They also read one token for the whole photo. Some box arms add box geometry from the Object Relation Transformer (Herdade et al., 2019).
- **Control arms** test why the box arms lose. GR gives each grid cell its own box. GB reads boxes plus grid cells. GR4 and GR16 read 4 or 16 coarser tiles. OC is a hybrid that keeps fine cells only inside detected boxes.

Arm names in the results: C reads the grid, BC reads boxes, and BG reads boxes with box geometry.

Findings, sealed test, CIDEr-D with greedy decoding (`results/sealed-test/`, `docs/sealed-test.md`):

- Boxes scored below grid cells: BC minus C is -0.056, 95% interval [-0.075, -0.036].
- The cause is mostly the number of pieces. Fewer tiles also score lower: GR4 minus GR is -0.092 [-0.115, -0.070].
- Box geometry gave no reliable gain: BG minus BC is +0.007 [-0.008, +0.021].
- The hybrid OC matched the full grid with about a third fewer pieces (43 against 65 on average). OC minus GR is -0.008 [-0.024, +0.009]. This code does not save compute yet.

A probe study swapped object features inside the model (`results/region-study/probes.md`). The captions changed less often in arms with fewer pieces. The models used box geometry, but the metrics did not register it.

## What is new, and what is not

- New: one panel puts the three tests, the grounding gap and the same metrics side by side. Also new: the worst-case result of the combined metric held on sealed images.
- Not new: the single tests come from earlier work. The wrong-image test mirrors PASCAL-50S (Vedantam et al., 2015). The wrong-object test is in the style of FOIL (Shekhar et al., 2017). The role swap comes from ARO. The hybrid arm uses known parts.
- `docs/research.md` lists the prior work and sources.

## Where this could go next: a live narrator for a robot

After the talk, the course professor said the metric question is a real research topic. One direction is robotics: a robot that describes what happens in front of its camera, live.

**What changes from photos to a live camera.**

- A camera sends about 30 frames each second. The encoder and decoder cannot keep up with every frame, and the decoder takes time for each word.
- So the narrator needs a gate. It compares each new frame with the last frame it described. It writes a new sentence only when the change is large enough.
- A gate that compares one vector per frame has the same weakness as the one-vector metrics. In a handover, where a person gives a cup to the robot, the same objects stay in view. Only who holds the cup changes, so the frame vector hardly moves. A gate that tracks each object and which hand touches it sees the change. This is a thought experiment with made-up signals, not a measurement.
- A narrator for actions needs a video decoder that reads several frames. Then it can say "picks up" or "hands over".

**The open problem that follows from our result.** A robot cannot know which kind of mistake its captioner makes next. So its self-check must hold up on every kind. That is the worst-case idea. But the BERTScore half of our combined metric needs human reference captions, and a live robot has none. CLIPScore needs only the image, and it had the lowest worst case of the main metrics (69% development, 66% sealed). So the research target is a check that needs no references and still has a high worst case.

**Possible first experiments.**

1. Run the three tests on checks that need only the image and the caption. Compare their worst cases with the combined metric.
2. Add a fourth test for video: two events in the wrong order. An example is "picks up the cup, then opens the drawer" against the reverse.
3. Measure how many handovers a one-vector gate misses against an object gate, at the same rate of false alarms.
4. Count by hand the mistakes of each kind that the grid decoder and the box decoder make. Then check which metrics see the difference.

Related work to read. Check each source before you cite it.

- Winoground (Thrush et al., 2022).
- Dense video captioning on ActivityNet Captions (Krishna et al., 2017).
- The video datasets Something-Something v2, EPIC-KITCHENS and Ego4D.
- Robot models that use vision-language models, such as PaLM-E and RT-2.

## Words used in this project

| Word | Meaning here |
|---|---|
| Metric | An automatic score that judges a caption |
| Reference | One of the 5 human captions of a Flickr8k photo |
| Reference-free | A metric that needs only the photo and the caption, such as CLIPScore |
| Arm | One decoder design, trained with 3 seeds |
| Development images | Images used while the team chose what to test. Results on them are exploratory |
| Sealed test | 1,000 images that nobody looked at, scored one time at the end |
| Worst case | The lowest of a metric's three test results |
| Grounding gap | How much of its score a caption keeps on the wrong image |

## Where to find things

| Topic | File |
|---|---|
| Metric study | `docs/metric-study.md`, `results/metric-panel/` |
| Sealed metric test | `docs/stage4-sealed.md`, `results/metric-panel/sealed/` |
| Region study (grid against boxes) | `docs/region-study.md`, `results/region-study/` |
| Sealed region test | `docs/sealed-test.md`, `results/sealed-test/` |
| Role-swap grammar check | `docs/role-swap-grammar.md` |
| Class talk script | `docs/talk-guide.md` |
| Report | `docs/paper/` |
| Prior work | `docs/research.md` |
| Data rules | `docs/data.md` |
