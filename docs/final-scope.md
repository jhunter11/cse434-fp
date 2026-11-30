# Final scope (frozen at 5 pm, November 30, 2026)

This page fixes what the final presentation and report cover.
Until 5 pm on November 30, the team can still add experiments that improve the final idea.
After 5 pm, new work goes in only if it fills a hole in one of the claims below.
All other work waits until after the report, or it stays out.

## The question

How much of the automatic score of a caption does a model earn without its own image?
Does a decoder that relates detected objects, instead of grid cells, change that share or the scores?

## What we present

| # | Claim area | Evidence | Status |
|---|---|---|---|
| 1 | Grounding gap: the score of each metric on the own image, against its score on other images | `scripts/grounding_gap.py`, midterm results, region-study scoring | Built. Main contribution candidate (`docs/audit-plan.md`, section 4a) |
| 2 | Region study: six matched arms (P, C, G, BC, BG, BGK), three seeds, six contrasts fixed in advance | `docs/region-study.md`, `results/region-study/` | Done November 30. Boxes score below grid cells. Box geometry gives no reliable gain |
| 3 | Probes of the trained arms: object swap (N1), geometry permutation (N2), unsupported object words (N3) | `scripts/region_probes.py`, `scripts/hallucination_proxy.py` | Done November 30 for all ten arms. Exploratory. The swap response follows the token count, and GB reads object words from its grid cells, not its boxes |
| 4 | What is new and what is a copy | `docs/audit-plan.md`, sections 1 and 4a | First literature pass done |
| 5 | Why boxes score lower: two simple reasons ruled out | `scripts/region_posthoc.py`, `results/region-study/posthoc.json` | Done November 30. Post hoc. Claim 6 gives the answer |
| 6 | Control arms: GR (grid cells through the region model), GB (cells plus boxes), GR4 and GR16 (4 or 16 uniform tiles) | `docs/region-study.md`, "Control arms" and "Tile-count controls" | Done November 30. Each design was committed before its training (`8112ca1`, `ce28c20`). Cells added to boxes recover the deficit (GB - BG CIDEr-D +0.074 [+0.029, +0.118]). Scores rise with the tile count, and the box arm scores between 4 and 16 tiles. So the deficit is mostly a token-count effect |
| 7 | Metric panel: which of seven metrics prefer the own image, the caption before an object swap, and a sentence before a role swap | `docs/metric-study.md`, `results/metric-panel/` | Done November 30. No metric wins all three tests. The tests are changed-target copies of PASCAL-50S HI, FOIL, and ARO (`docs/audit-plan.md`, section 4b) |

Every number comes from the 200 confirmation images. The team has seen those images, so every result is exploratory.
Released BLIP base and large are reference rows, not competitors.

## Out of scope

- LLM or VLM judges. The metric panel covers the n-gram, embedding, and NLI families. A judge adds cost and prompt choices without a new family.
- More arms beyond the four control arms, and other encoders, decoders, or tuning. Every arm uses the one fixed recipe.
- Changes to training length or early stopping. The best epoch was 5 to 7 of 30 in every run. We report this as a cost, not a result.

## After the presentation, only if the report needs it

- Human binding labels (N4). The forms are ready (`docs/binding-probes.md`). Without them, no slide claims better binding.
- One sealed test1000 run, after the owner approves it. Until then, no result is a test result.
- A full read of two papers for the literature check (`docs/audit-plan.md`, section 4a).
- Removal of duplicated training code. This changes no result.
