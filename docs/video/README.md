# Explainer video and slide clips

The folder holds three silent video products. None of them has a voice or music. The presenter talks over the slide clips.

| Product | File | Photos | Where it lives |
|---|---|---|---|
| Slide clips, 7 clips, 2 min 8 s in total | `outputs/video/clips/Clip*.mp4` and `outputs/video/clips/all-clips.mp4` | Real Flickr8k photos, adults and animals only | The local machine only. `outputs/` is git-ignored. |
| Public cut, 78 s | `captionbench-explainer.mp4` | Drawn stand-ins only | This folder. It came from the scene at commit 3dc4851. |
| Class cut, 5 min 20 s | `outputs/video/captionbench-explainer-class.mp4` | Real Flickr8k photos | The local machine only. Superseded by the slide clips. |

Use the slide clips for the class talk. Keep them out of the public repository, because they show Flickr8k photos.

Do not use the class cut. It shows a child in its object-swap scene. It also draws the detector boxes and the grid on the full photo. The encoder and the detector see only a square centre crop (Resize 256, CenterCrop 224), so its boxes sit in the wrong place. The slide clips draw that crop.

## The slide clips

`clips.py` holds one scene for each clip. Each clip carries one idea and ends on a hold, so the presenter can talk.

| Clip | Length | What it shows |
|---|---|---|
| `Clip1Captioner` | 19 s | How the caption model reads a photo: 16 x 16 patches, 64 pieces, then one word at a time. The training goal is to guess the next word of the human captions. |
| `Clip2WrongPhoto` | 20 s | A caption moves to the wrong photo. CLIPScore keeps 61% of its score and CIDEr-D keeps 8%. CLIPScore still rates the right photo higher in 97% of pairs. |
| `Clip3TwoWays` | 17 s | The grid model gets 64 equal pieces. The box model gets the whole photo plus one piece for each detected box, 5 pieces here. |
| `Clip4FewerPieces` | 16 s | On the 1,000 sealed test photos, fewer tiles give a lower CIDEr-D. The box model, at 7.1 pieces on average, scores between 4 and 16 tiles. |
| `Clip5Hybrid` | 15 s | The hybrid keeps the cells under the boxes and averages the rest. On the sealed test photos it uses a third fewer pieces than 64 cells and gets the same score. |
| `Clip6SwapOnePhoto` | 26 s | Probe N1 on one photo: the features of an eagle replace the features of a dog. The caption of the grid model names a bird. The caption of the box model still names a dog. |
| `Clip7SwapAllPhotos` | 15 s | Over 200 photos, grid models name the swapped-in object in 63% to 65% of captions. Box models do so in 39% to 40%. A box-design model with 64 cells reaches 63%, and one with 4 tiles reaches 39%. |

### The photos

- `534886684_a6c9f40fa1.jpg`, a man who walks a black dog, carries clips 2 to 5. Clip 2 moves its caption from decoder G (seed 17) to its real grounding-gap donor. The donor is `3474985112_24ef46e82d.jpg` (cyclic shift 151), an adult cyclist.
- `3235746553_a40416c00e.jpg`, a brown dog on a beach, carries clips 1 and 6. Its probe N1 donor is `3242088278_43eea5d17e.jpg`, a bald eagle. We found the donor by a rebuild of `swap_plan` in `scripts/region_probes.py` with seed 20261130.
- Clip 6 shows seed 43 of decoders G and BG, so both runs come from the same seed. The clip also counts all three seeds. G names a bird after the swap in 3 of 3 runs, and BG in 1 of 3.

### What the clips claim and what they do not

- Clips 4 and 5 show the sealed test: 1,000 photos and one run (`docs/sealed-test.md`). Clips 2, 6, and 7 show the 200 confirmation photos, which the team saw. Each of these clips says which on screen.
- The clips do not say why box models follow a swap less often. Clip 7 shows the control result: a box-design model with 4 tiles behaves like the box models. The report rules out the whole-view token as the cause.
- Clip 7 states the caveat from the report: the swap changes more pieces in grid models than in box models.
- Mosaics and pasted crops draw features as pixels. Each clip that uses one says so on screen.

## How to render

Use Manim Community 0.22.1. The scenes need no LaTeX. They need `data/flickr8k/` and `outputs/region-study/` on the local machine. Run these commands from the repository root:

```
manim -r 1920,1080 --frame_rate 30 docs/video/clips.py -a
manim -r 1920,1080 --frame_rate 30 docs/video/captionbench_explainer.py CaptionBench
```

## Where the numbers come from

The scenes read every result from `results/metric-panel/`, `results/region-study/`, and `results/sealed-test/`. They read every caption from its run file in `outputs/region-study/`.
Asserts compare each result with the rounded value in `docs/paper/report.md`. A changed result file stops the render.
The class cut takes its token averages (BG 7.39 and OC 43.0) from `docs/region-study.md`. The clips compute the test averages (BG 7.1 and OC 44.5) from `outputs/sealed-test/cache/detections.json` with the same rule.
The kept-cell rule in the scenes copies `object_cell_mask` in `src/captionbench/custom/region_data.py`. Both give 22 cells for the man-and-dog photo.
