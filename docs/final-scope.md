# Scope until the 5 pm team meeting, and after it (November 30, 2026)

This page sets the work from 15:30 until the team meeting at 5 pm, and the rules after the meeting.
It replaces the earlier version of this page (see the git history).
Every result below uses the 200 confirmation images. The team has seen them, so every result is exploratory.

## The question

1. How much of the score of a caption does a model earn without its own image? Which metrics can tell?
2. Does a decoder that relates detected objects write better captions than a decoder over grid cells? If not, why not?

## What is done

| # | Claim | Result | Evidence |
|---|---|---|---|
| 1 | Grounding gap | A caption keeps about 7% of its CIDEr-D on the wrong image, 42% of its METEOR, and 60% of its CLIPScore. This share follows the zero point of each metric, so it cannot rank metrics | `scripts/grounding_gap.py`, `docs/region-study.md` |
| 2 | Metric panel | Seven metrics, three pairwise tests (own image, object swap, role swap). No metric wins all three. Single-vector scores lose on word order | `docs/metric-study.md`, `results/metric-panel/` |
| 3 | Region study | Boxes score below grid cells (BC - C CIDEr-D -0.084 [-0.127, -0.041]). Box geometry and the per-box class loss give no reliable gain | `docs/region-study.md`, `results/region-study/` |
| 4 | Control arms | The box deficit is mostly an effect of the number of visual tokens. Detected boxes add nothing on top of the grid cells | GR, GB, GR4, GR16 in `docs/region-study.md` |
| 5 | Probes | The object-swap response follows the token count. GB reads object words from its grid cells, not its boxes. The models use geometry, but the metrics do not register it | `results/region-study/probes.md` |
| 6 | Background check | Averaging the cells outside the boxes costs nothing measurable. Averaging the cells inside the boxes costs CIDEr-D | `results/region-study/object-cell-check.json` |
| 7 | Hybrid arm OC | The detector chooses where the fine grid cells go. OC matched GR with a third fewer visual tokens (43 against 65): CIDEr-D -0.002 [-0.043, +0.035]. The planned bound of 0.04 was missed by 0.003, and this code saves no compute | `docs/region-study.md`, "Hybrid arm OC" |
| 8 | New and copied work | An evaluation and analysis project. OC is a token saving built from known parts, not a new method with a proven benefit | `docs/audit-plan.md` |

## Until the 5 pm meeting

One experiment, then documents. Nothing else starts.

Status at 15:58: OC is trained, scored, and probed, and claim 7 above has its result. Only documents remain before the meeting.

| Time | Work | Done when |
|---|---|---|
| 15:30 to 16:00 | Build the hybrid arm OC with a unit test. Write its predictions in `docs/region-study.md`. Commit and push before training | The pre-registration commit is on GitHub |
| 16:00 to 16:15 | Train OC with seeds 17, 29, and 43 | Three runs and their caption files |
| 16:15 to 16:30 | Score all eleven arms with one scorer. Run N1, N2, and N3 for OC | The result files exist |
| 16:30 to 16:50 | Write the OC results against the predictions. Update this page and the slide outline. Commit and push | The commit is on GitHub |

**The hybrid arm OC.** It uses the detector to choose where detail goes, not as a feature:

- the whole-view token;
- every 8 x 8 grid cell whose center lies inside a detected box;
- every cell inside the box that joins the two top boxes, which holds a possible interaction;
- one background token per quarter of the image: the mean of the cells that are left.

OC has 43 tokens per image on average on the confirmation images. GR has 65. OC uses the fixed recipe and no per-box loss.

**Predictions** (also committed in `docs/region-study.md` before training):

| Contrast | Prediction |
|---|---|
| OC - GR | No reliable change |
| OC - GR16 | OC scores higher |
| OC - BG | OC scores higher |

**Claim rule.** If the lower end of the OC - GR CIDEr-D interval (greedy) is above -0.04, the claim is: "a third fewer visual tokens (43 against 65), at most 0.04 CIDEr-D lower". If it is not, we report the loss.

**Stop rule.** If OC is not scored by 16:30, it goes to the meeting as "not run". No other experiment starts before the meeting.

## Out of scope before the meeting

- Overlapping (staggered) tiles. The check of split objects gave a weak, unreliable sign for 4 tiles and none for 16 tiles. OC tests the same idea more directly.
- A random-box control, more seeds, other encoders or detectors, new feature extraction, tuning, and LLM judges.
- Metric fusion and a RefCLIPScore baseline. This is decision 2 for the meeting.
- Human binding labels (N4). The forms are ready in `docs/binding-probes.md`.

## Decisions for the 5 pm meeting

1. **The sealed test run.**
   - What: score the trained arms once on the 1,000 test images. No arm needs training again. The checkpoints of every arm exist.
   - Why: until this run, every slide must say "exploratory". The test images can be used only once.
   - Cost: about one hour on the RTX 5070.
   - Options: all arms, only the six planned arms, or no test run.
   - Recommendation: all arms. Name the six planned contrasts as the primary results.
2. **One evaluation experiment after the meeting: metric fusion.**
   - What: add RefCLIPScore, the standard metric that joins the image score and the references. Then fix one fusion of CLIPScore and BERTScore before any number exists, and test it on the three panel tests.
   - Why: the panel ends with "no metric wins all three tests". A fusion could give a constructive answer.
   - Cost: about 45 minutes, with no training.
   - Recommendation: run it only if the test run happens, so that the test images confirm it. Otherwise leave it out.
3. **The story of the talk.** Recommendation: the outline in `docs/presentation-outline.md`. The metric panel comes first, then the region study, the control arms, and the probes.
4. **Who does what.** Tasks: the test run, the figures, the slides, and the report.

## After the meeting

- The scope freezes. New work goes in only if it fills a hole in a claim on this page.
- Work order: the sealed test run (if the team approves it), the figures, the slides, and the report.
- Flickr photos, captions, references, and ratings stay out of the public repository.
- Local runs and the November 13 cloud runs stay in separate comparisons.
