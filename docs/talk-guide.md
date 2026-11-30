# CaptionBench: guide for the 8-minute class talk

The talk has three speakers and runs 8 minutes, clips included. Speaker 1 has about 4 minutes. The audience knows transformers, encoders, and decoders. It has not seen image models or our midterm project.

The slide clips are in `outputs/video/clips/` on the local machine (see `docs/video/README.md`). They are silent and run 2 minutes 8 seconds in total. Talk over them.

## The story in four sentences

1. A caption model reads a photo as a set of pieces and writes a sentence one word at a time.
2. We tested the automatic graders that score captions: each grader misses a different kind of mistake.
3. We tested what the model should read: object boxes made captions worse than a grid, mostly because boxes give the model fewer pieces.
4. With fewer pieces, the caption also followed a swapped object less often.

## Words to use

| Word | What it means here |
|---|---|
| Piece (image token) | One vector of 768 numbers that describes one part of the photo. The decoder reads pieces as a language model reads word tokens. |
| Encoder | DINOv2, a vision transformer that another team trained. We keep it frozen. It turns the photo into pieces. |
| Decoder | Our small transformer. It writes the caption one word at a time and attends to the pieces. |
| Loss | What training makes smaller. Here: the cross-entropy of the next word against the human captions. We did not change the loss. |
| Grader (metric) | A score that judges a finished caption. CIDEr-D compares its words with five human captions. CLIPScore compares the caption with the photo itself. |
| Model (arm) | One decoder design. We trained 11 designs, each 3 times with different random seeds. |
| Confirmation photos | 200 photos that no model trained on. Clips 2, 6, and 7 use them. The team saw them while it chose what to test, so we call the results exploratory. |
| Sealed test | 1,000 photos that nobody looked at, scored once at the end. |

## Running order

| Time | Speaker | Topic | Clip |
|---|---|---|---|
| 0:00 to 0:30 | 1 | Title and the two questions | none |
| 0:30 to 1:30 | 1 | How a caption model reads a photo | Clip 1, 19 s |
| 1:30 to 2:40 | 1 | Does the grader look at the photo? | Clip 2, 20 s |
| 2:40 to 3:15 | 1 | No grader passes every test | none, use the panel table |
| 3:15 to 4:00 | 2 | Grid or boxes? | Clip 3, 17 s |
| 4:00 to 5:00 | 2 | Fewer pieces, lower score | Clip 4, 16 s |
| 5:00 to 5:30 | 2 | The hybrid | Clip 5, 15 s |
| 5:30 to 6:45 | 3 | The swap test | Clip 6, 26 s, then Clip 7, 15 s |
| 6:45 to 7:15 | 3 | The sealed test on 1,000 new photos | none |
| 7:15 to 8:00 | 1 | Takeaways and limits | none |

## What to say

### 0:00, the two questions (speaker 1)

"An image captioner gets a photo and writes a sentence. We asked two questions. First: when a computer grades a caption, does the grade depend on the photo? Second: should the model read the photo as a grid, or as a list of detected objects?"

### 0:30, Clip 1: how the model reads a photo (speaker 1)

- "The encoder is DINOv2, a vision transformer. We did not train it. It cuts a square crop of the photo into 16 by 16 patches and turns each patch into 768 numbers."
- "We average each 2 by 2 block, so the photo becomes 64 pieces. For the decoder, these pieces are like 64 word tokens."
- "Our decoder is a small transformer, like a tiny GPT. It writes one word at a time, and each word attends to all 64 pieces."
- "Training is ordinary next-word prediction: cross-entropy against five human captions per photo, on 6,000 photos."

### 1:30, Clip 2: does the grader look at the photo? (speaker 1)

- "After training, a grader scores each caption. CIDEr-D compares the words with the human captions. CLIPScore compares the caption with the photo."
- "Our test: give the grader a caption from the wrong photo. CIDEr-D falls to 8% of its normal score. CLIPScore keeps 61%."
- "That does not mean CLIPScore is fooled. Show it both photos, and it rates the right one higher 97% of the time. Its scale just never gets near zero."
- "So one score on its own tells you little. Compare scores; do not read one alone."

### 2:40, the panel table: no grader passes every test (speaker 1)

Show the three-test table from the report.

- "We ran three tests. Does the grader prefer the caption's own photo? Does it notice when the roles swap, 'a man chases a dog' against 'a dog chases a man'? Does it notice when the object changes?"
- "CLIPScore is best at the photo test, 0.973, and worst at the role swap, 0.693. BERTScore is best at the role swap, 0.920. A sentence-embedding score is best at the object change, 0.814."
- "No grader won all three. Each one misses a different mistake, so use several."

### 3:15, Clip 3: grid or boxes? (speaker 2)

- "A popular idea in captioning: run an object detector first and give the decoder one piece per object."
- "Here the detector finds a dog, a man, and two cars. Each box becomes one piece, and one more piece holds the whole photo. That is 5 pieces, against 64 for the grid."
- "The man covers 18 grid pieces. As a box, he is 1 piece. Everything inside the box gets averaged together."

### 4:00, Clip 4: fewer pieces, lower score (speaker 2)

- "The box models wrote worse captions. On 1,000 sealed test photos, CIDEr-D was 0.594 for the box model and 0.636 for the grid model. The difference is −0.042, and its 95% interval runs from −0.062 to −0.021."
- "On the 200 photos that we explored first, the gap looked twice as large: −0.080. The direction held. The size shrank."
- "To find out why, we built control models with the box model's design but uniform tiles: 4, 16, and 64. Fewer tiles gave lower scores."
- "On the sealed photos: 4 tiles 0.549, 16 tiles 0.604, 64 cells 0.641. The box model, with 7.1 pieces on average, scores 0.594, between 4 and 16 tiles."
- "Boxes did not fail because they are boxes. They failed because they are few. With the same few pieces, detected boxes even beat 4 uniform tiles."

### 5:00, Clip 5: the hybrid (speaker 2)

- "If the count matters, can we spend pieces better? The hybrid keeps the fine cells under the boxes and averages the background into at most 4 pieces."
- "On the sealed photos it uses 44.5 pieces against 65 and gets the same score: difference −0.008, interval −0.024 to +0.009."
- "Before the test, we wrote down a rule: the hybrid may lose at most 0.04. It passed. It saves pieces. It does not improve captions."

### 5:30, Clips 6 and 7: the swap test (speaker 3)

- "Does the caption follow what is in the photo? Inside the model, we replace the dog's features with an eagle's from another photo."
- "The grid model now writes 'a bird is standing on the beach'. The box model still writes about a dog."
- "Over 200 photos, grid models named the new object in 63% to 65% of captions, and box models in 39% to 40%."
- "Again it is the count. The box design with 64 cells reached 63%. With 4 tiles it fell to 39%."
- "Two caveats. In a grid model, the swap changes more pieces. And these swap numbers come from the 200 photos that we explored, not from the sealed test."

### 6:45, the sealed test (speaker 3)

- "Before the talk, we ran every trained model once on 1,000 photos that nobody had looked at. We wrote the rules for judging the result before the run."
- "The main findings held: boxes caption worse than a grid, fewer pieces caption worse, and the hybrid matches 64 cells."
- "Two smaller findings reversed. A geometry bonus for the grid, under beam search, disappeared. A cost that we blamed on the box-style design disappeared too."
- "Most effects are smaller on the new photos. That is normal when you choose what to report from the photos that you explored."

### 7:15, takeaways and limits (speaker 1)

- "One: do not trust a single grader. Each one misses a different mistake. Use several, and add targeted tests such as the swap."
- "Two: detected boxes did not help. What mattered was how many pieces the decoder reads. Fewer pieces gave worse captions and captions that followed the photo less."
- "Limits: one dataset, Flickr8k. One frozen encoder, one detector, and small decoders."
- "A next step that we did not test: train the decoder with a reward that combines several graders."

## Answers to hard questions

**"Did you train with a better loss?"** No. Every model trains with the same next-word loss. We tested graders, which score captions after training. A training reward that combines graders is a sensible next step, but we did not test it.

**"So CLIPScore is fooled 61% of the time?"** No. The 61% is the share of its normal score that a wrong-photo caption keeps. CLIPScore is a scaled cosine similarity, and unrelated text and photos still have a cosine well above zero. When CLIPScore compares the two photos directly, it picks the right one in 97% of pairs. The 61% describes where its scale starts. It does not rank graders.

**"Why did boxes do worse? Would smaller boxes help?"** Each box becomes one piece, so the decoder gets about 7 pieces instead of 64. Detail inside a box is averaged away, and the background has only the whole-photo piece. The tile controls show that the piece count explains most of the gap. More or smaller boxes per photo might help. We did not test that.

**"Does it generalize to new photos?"** Within Flickr8k, yes for the main findings. We explored on 200 photos that no model trained on. Then we ran every model once on 1,000 sealed photos, with the judging rules written first. The box gap, the piece-count effect, and the hybrid result held there. We did not test other datasets or other encoders.

**"Why are the effects smaller on the test photos?"** We picked what to study and report while we looked at the 200 exploration photos. Effects chosen that way tend to look larger than they are. The 1,000 sealed photos also give intervals about 2.3 times narrower, so they measure the size better. Every model scores lower on the test photos, and the order of the models stays almost the same.

**"What is the 95% interval?"** We resample the photos 2,000 times and recompute the difference each time. The interval holds the middle 95% of those differences. An interval that does not cross zero means the difference is reliable at that level for these photos.

**"Why three seeds?"** Training is random. We trained each design three times and averaged, so one lucky run cannot decide a result.

**"Why a frozen encoder?"** It keeps the photo features fixed, so only the decoder's input changes between designs. It also kept training within one consumer GPU.

## What not to claim

- Do not say that CLIPScore is fooled 61% of the time.
- Do not say that a combined loss or reward fixes the graders. We did not test it.
- Do not say that boxes are worse in general. We tested one encoder, one detector, and one dataset.
- Do not say why box models follow a swap less often. The controls point to the piece count. The report rules out the whole-photo piece as the cause.
- Quote the sealed test numbers for the region study. The grader panel, the fusion, and the swap test have no sealed result yet, so call them exploratory.
- Do not claim the grid geometry bonus or the cost of the box-style design. Both reversed on the sealed photos.

## Sealed test results

The run happened one time on November 30, 2026, on the 1,000 test photos. The protocol froze first, in commit a75d915. The results are in commit 36f30cc. Details: `docs/sealed-test.md` and `results/sealed-test/`.

CIDEr-D, greedy decoding. Each value is a difference with its 95% interval.

| Contrast | Sealed test, 1,000 photos | Exploration, 200 photos | Label |
|---|---|---|---|
| Boxes minus grid (BG − G) | −0.042 [−0.062, −0.021] | −0.080 [−0.130, −0.032] | Held |
| Boxes minus cells, no geometry (BC − C) | −0.056 [−0.075, −0.036] | −0.084 [−0.127, −0.041] | Held |
| 4 tiles minus 64 cells (GR4 − GR) | −0.092 [−0.115, −0.070] | −0.077 [−0.130, −0.027] | Held |
| 16 tiles minus 64 cells (GR16 − GR) | −0.037 [−0.053, −0.020] | −0.036 [−0.082, +0.005] | New effect |
| 4 tiles minus boxes (GR4 − BG) | −0.045 [−0.064, −0.025] | −0.032 [−0.079, +0.015] | New effect |
| Hybrid minus 64 cells (OC − GR) | −0.008 [−0.024, +0.009] | −0.002 [−0.043, +0.035] | Still no effect |
| Box-style design minus grid (GR − G) | +0.005 [−0.010, +0.020] | −0.035 [−0.069, −0.002] | Reversed |

- **Held.** Box models caption worse than grid models, with both decodes. Fewer pieces cost more.
- **New, small.** 16 tiles also cost. Boxes beat 4 tiles. The relation block (C − P, −0.018) and the per-box class loss (BGK − BG, −0.019) cost a little.
- **Reversed.** The grid geometry gain under beam search (G − C, +0.039 before, −0.006 now) and the cost of the box-style design (GR − G).
- **Hybrid rule.** The lower end of the interval, −0.024, is above −0.04, so the hybrid claim holds.
- **Graders.** A wrong-photo caption keeps 60% of its CLIPScore on the test photos, against 61% before. CIDEr-D keeps 8% on both.
- **Limits.** The run judged 120 intervals with no correction, so a few new effects can be chance. Nine of the ten new CIDEr-D effects are below 0.05. The swap test, the grader panel, and the fusion did not run on the sealed photos.
