# Explainer video

There are two cuts of one silent film. Neither has a voice or music. The text on screen carries the content.

| Cut | File | Photos | Where it lives |
|---|---|---|---|
| Public cut, 78 s | `captionbench-explainer.mp4` | Drawn stand-ins only | This folder. It came from the scene at commit 3dc4851. |
| Class cut, 5 min 20 s | `outputs/video/captionbench-explainer-class.mp4` | Real Flickr8k photos | The local machine only. `outputs/` is git-ignored. |

Keep the class cut out of the public repository and use it for class only. It shows Flickr8k photos.

## What the class cut shows

One real confirmation photo carries the film: a man who walks a black dog (`534886684_a6c9f40fa1.jpg`).

- The grounding gap moves decoder G's caption for this photo to one of its real donor photos (cyclic shift 151).
- The object-swap test uses the probe N1 edit for this photo. The cells under the dog box get the content of the top box of donor photo `2123932281_1a4fd38455.jpg`, a girl. The captions before and after are decoder G's real outputs (seed 29).
- The region study draws the 64-cell mesh and the four detector boxes (dog, person, two cars) on the same photo. Then it shows the OC tokens for this photo: 22 kept cells, 4 quarter means, and the whole view, for 27 tokens.

Each caption stays on screen for 1.0 s plus 0.28 s per word, and key results stay longer.

## How to render it again

Use Manim Community 0.22.1. The scene needs no LaTeX. It needs `data/flickr8k/` and `outputs/region-study/` on the local machine. Run this command from the repository root:

```
manim -r 1920,1080 --frame_rate 30 docs/video/captionbench_explainer.py CaptionBench
```

## Where the numbers come from

The scene reads every result from `results/metric-panel/` and `results/region-study/`. It reads every caption from its run file in `outputs/region-study/`.
Asserts compare each result with the rounded value in `docs/paper/report.md`. A changed result file stops the render.
The two token averages (BG 7.39 and OC 43.0) come from `docs/region-study.md`, as in `scripts/make_final_figures.py`.
The kept-cell rule in the scene copies `object_cell_mask` in `src/captionbench/custom/region_data.py`. Both give 22 cells for this photo.

Every result is exploratory. Every number uses 200 photos that the team has seen.
