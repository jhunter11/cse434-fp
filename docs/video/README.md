# Explainer video

`captionbench-explainer.mp4` is a silent film of 78 seconds at 1920 x 1080 and 30 frames per second.
It shows the two questions of the project in the order of the slides: the metric panel, then the region study.
It has no voice and no music. The text on screen carries the content.

`captionbench_explainer.py` is the Manim scene that makes the film.
The docstring at the top gives the shot list, the reason for each cut, and the colour meanings.

## How to render it again

Use Manim Community 0.22.1. The scene needs no LaTeX. Run this command from the repository root:

```
manim -r 1920,1080 --frame_rate 30 docs/video/captionbench_explainer.py CaptionBench
```

## Where the numbers come from

The scene reads every result from `results/metric-panel/` and `results/region-study/`.
Asserts compare each result with the rounded value in `docs/paper/report.md`. A changed result file stops the render.
The two token averages (BG 7.39 and OC 43.0) come from `docs/region-study.md`, as in `scripts/make_final_figures.py`.
We made up the example image, its boxes, and its caption. No Flickr8k photo or caption is in the film.
The example token count (41) uses the cell rule of `object_cell_mask` in `src/captionbench/custom/region_data.py`.

Every result is exploratory. Every number uses 200 images that the team has seen.
