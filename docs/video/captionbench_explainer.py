"""CaptionBench explainer, class cut: a silent film of 5 min 20 s in the 3Blue1Brown manner.

Render with Manim Community 0.22.1 from the repository root. No LaTeX is needed.

    manim -r 1920,1080 --frame_rate 30 docs/video/captionbench_explainer.py CaptionBench

The film uses Flickr8k photos from data/flickr8k and model captions from outputs/region-study. Both
folders are git-ignored, so the render runs only on a machine that holds the dataset and the runs. The
rendered film holds Flickr8k photos: keep it for class use and out of the public repository. The public
cut with drawn stand-ins (docs/video/captionbench-explainer.mp4) came from commit 3dc4851.

Intent: the viewer leaves knowing two things. No caption metric wins all three grounding tests. Detected
boxes cost score because they cut the number of visual tokens; a hybrid that lets the boxes choose which
grid cells stay fine scores like the full grid with fewer tokens. Every result is exploratory.

One real photo carries the film: a man walking a black dog (534886684_a6c9f40fa1.jpg, a confirmation
image). The detector finds a dog, the man, and two cars. Probe N1 gives the cells under the dog box the
content of the top box of donor image 2123932281_1a4fd38455.jpg, a girl. The donor comes from swap_plan in
scripts/region_probes.py with probe seed 20261130. Every caption on screen is a real decoder output read
from its file.

Pacing: each caption holds for 1.0 s plus 0.28 s per word, and key results hold longer.

Shots. The camera is one fixed 2D frame. Each shot names its framing and the reason for the cut.
  A1 HOOK      Medium. The photo and decoder G's caption; the caption moves to a donor photo; a meter
               fills to 0.61. Reason: the strangest fact first, a score that survives the wrong photo.
  A2 BLIND     Wide. The meter becomes one of seven bars. Reason: the share differs by metric.
  A3 TURN      The other bars dim; 0.973 appears. Hold. Reason: the paradox shows why the ratio
               cannot rank metrics.
  A4 TESTS     The three pairwise tests, one real or worked example each. Object swap on the photo:
               the girl's box content flies into the cells under the dog; captions before and after.
               Reason: the table means nothing until the viewer has seen each test once.
  A5 PANEL     Wide table; columns arrive one by one. Hold on "no metric wins all three".
  B1 GRID      The photo; the 8 x 8 mesh draws over it. Reason: the decoder's input, a new picture.
  B2 BOXES     The four detector boxes land one by one with class and score.
  B3 DEFICIT   Two bars from zero, G and BG. Reason: the deficit before its cause.
  B4 LADDER    Axes; tile points draw left to right; BG lands between 4 and 16 tiles.
  B5 HYBRID    The photo again: the box joining the top two, the kept cells in aqua, one mean per
               quarter. Reason: shows how OC uses boxes, on the same photo.
  B6 RESULT    The ladder returns; OC lands beside GR; the claim rule. Hold.
  C1 SWAP      Bars: how often each decoder names the swapped-in object. Reason: the payoff of the
               swap from A4, and the token count again.
  D1 END       Limits, photo credit, and the repository.

Colour meanings, fixed for the whole film: ink tones for metrics; blue for grid cells and uniform tiles;
orange for detector boxes; aqua for the hybrid OC and the cells it keeps fine.
"""
import json
import math
from pathlib import Path

import numpy as np
from manim import (BOLD, DOWN, LEFT, RIGHT, UL, UP, Axes, Create, DashedLine, DashedVMobject, Dot, FadeIn, FadeOut,
                   Group, GrowFromEdge, ImageMobject, Indicate, LaggedStart, Line, ManimColor, Rectangle,
                   ReplacementTransform, RoundedRectangle, Scene, Square, Text, ValueTracker, VGroup, always_redraw,
                   config, interpolate_color)
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
IMAGES = ROOT / "data" / "flickr8k" / "Flicker8k_Dataset"
WORK = ROOT / "outputs" / "region-study"

SURFACE = "#1a1a19"
INK = "#f0efec"
INK_2 = "#b9b7b1"
DIM = "#6f6d68"
BLUE = "#3987e5"
ORANGE = "#d95926"
AQUA = "#199e70"
MONO = "Consolas"
READ_BASE, READ_PER_WORD, EXTRA_SCALE = 1.0, 0.28, 0.75
config.background_color = SURFACE
Text.set_default(font="Segoe UI")


def load(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


PANEL = load("results/metric-panel/metric-panel.json")
ROLE = load("results/metric-panel/role-swap.json")["summary"]
STUDY = load("results/region-study/region-study.json")
N1 = load("results/region-study/probes.json")["n1"]["variants"]["swap1"]
DETECTIONS = json.loads((WORK / "cache" / "detections.json").read_text(encoding="utf-8"))

NAMES = {"bertscore_f1": "BERTScore F1", "clipscore": "CLIPScore", "meteor": "METEOR", "sbert_cosine": "Sentence embedding",
         "bleu4_sentence": "BLEU-4", "nli_entailment": "NLI entailment", "cider_d": "CIDEr-D"}
TABLE_ORDER = ["bleu4_sentence", "meteor", "cider_d", "clipscore", "bertscore_f1", "sbert_cosine", "nli_entailment"]
BLIND = {k: PANEL["blind_share"][k]["all decoders"] for k in NAMES}
OWN = {k: PANEL["summary"]["own_image_preference"]["all decoders"][k]["value"] for k in NAMES}
OBJ = {k: PANEL["summary"]["object_swap_preference"]["all decoders"][k]["value"] for k in NAMES}
ROLE_SWAP = {k: ROLE[k]["prefers_original"] for k in NAMES}
TOKENS = {"GR4": 5, "GR16": 17, "GR": 65, "G": 64, "BG": 7.39, "OC": 43.0}
ADOPTED = {arm: N1["arms"][arm]["adopted"]["seed_average"] for arm in N1["arms"]}

IMAGE = "534886684_a6c9f40fa1.jpg"           # a man walking a black dog
DONOR_IMAGE = "3474985112_24ef46e82d.jpg"    # its grounding-gap donor at cyclic shift 151
SWAP_DONOR = "2123932281_1a4fd38455.jpg"     # its N1 donor: top box "person", a girl


def cider(arm):
    entry = STUDY["table"][f"{arm}/greedy"]["cider_d"]
    return entry["mean"], entry["sd"]


def contrast(name):
    for row in STUDY["contrasts"]:
        if row["contrast"] == name and row["decode"] == "greedy" and row["metric"] == "cider_d":
            return row["difference"], row["ci95"]
    raise KeyError(name)


def signed(value):
    return f"{value:+.3f}".replace("-", "−")


def interval(name):
    diff, (low, high) = contrast(name)
    return f"{signed(diff)} [{signed(low)}, {signed(high)}]"


def decoder_caption(arm, seed, probe=None):
    """The caption a run wrote for IMAGE, before (probe None) or after a probe edit."""
    name = f"probes/region-{arm}-s{seed}-{probe}.jsonl" if probe else f"confirm-region-{arm}-s{seed}.jsonl"
    for line in (WORK / name).read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["image_id"] == IMAGE:
            return row["caption"]
    raise KeyError((arm, seed, probe))


def confirm_order():
    return sorted(json.loads((ROOT / "configs" / "partition" / "confirm-ids.json").read_text(encoding="utf-8")))


# The report's rounded numbers. A changed result file stops the render here.
assert f"{BLIND['clipscore']:.2f}" == "0.61" and f"{BLIND['cider_d']:.2f}" == "0.08"
assert f"{BLIND['bertscore_f1']:.2f}" == "0.67" and f"{BLIND['meteor']:.2f}" == "0.43"
assert f"{OWN['clipscore']:.3f}" == "0.973" and f"{OBJ['sbert_cosine']:.3f}" == "0.814"
assert f"{ROLE_SWAP['clipscore']:.3f}" == "0.693" and f"{ROLE_SWAP['bertscore_f1']:.3f}" == "0.920"
assert [f"{cider(a)[0]:.3f}" for a in ("GR4", "GR16", "GR", "BG", "OC", "G")] == \
    ["0.607", "0.649", "0.684", "0.639", "0.682", "0.719"]
assert interval("BG - G") == "−0.080 [−0.130, −0.032]"
assert interval("GR4 - GR") == "−0.077 [−0.130, −0.027]"
assert interval("OC - GR") == "−0.002 [−0.043, +0.035]"
assert [f"{ADOPTED[a]:.3f}" for a in ("GR4", "GR")] == ["0.390", "0.626"]
assert all(0.625 < ADOPTED[a] < 0.655 for a in ("P", "C", "G")) and all(0.385 < ADOPTED[a] < 0.405
                                                                        for a in ("BC", "BG", "BGK"))
assert f"{N1['mean_grid_cells_replaced']:.1f}" == "22.5"

# The example photo and its real donors.
order = confirm_order()
assert order[(order.index(IMAGE) + 151) % len(order)] == DONOR_IMAGE
BOXES = DETECTIONS[IMAGE]["boxes"]
LABELS = DETECTIONS[IMAGE]["labels"]
SCORES = DETECTIONS[IMAGE]["scores"]
assert LABELS == ["dog", "person", "car", "car"]
assert DETECTIONS[SWAP_DONOR]["labels"][0] == "person"
HOOK_CAPTION = decoder_caption("g", 17)
SWAP_BEFORE, SWAP_AFTER = decoder_caption("g", 29), decoder_caption("g", 29, "swap1")
assert "dog" in HOOK_CAPTION and "dog" in SWAP_BEFORE and "dog" not in SWAP_AFTER and "girl" in SWAP_AFTER


def span(low, high, size):
    """Cells whose centers lie in [low, high], as in captionbench.custom.probes.covered_cells."""
    first = max(0, math.ceil(low * size - 0.5))
    last = min(size, math.floor(high * size - 0.5) + 1)
    if last <= first:
        first = min(size - 1, int((low + high) / 2 * size))
        last = first + 1
    return first, last


def joining_box(a, b):
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def oc_mask(boxes, size=8):
    """The OC rule of captionbench.custom.region_data.object_cell_mask, with the joining box."""
    boxes = list(boxes)
    if len(boxes) >= 2:
        boxes.append(joining_box(boxes[0], boxes[1]))
    keep = set()
    for x1, y1, x2, y2 in boxes:
        r0, r1 = span(y1, y2, size)
        c0, c1 = span(x1, x2, size)
        keep |= {(r, c) for r in range(r0, r1) for c in range(c0, c1)}
    return keep


KEEP = oc_mask(BOXES)
assert len(KEEP) == 22   # object_cell_mask on this photo's cached boxes also gives 22 (checked 2026-11-30)
QUARTERS = [[(r, c) for r in range(8) for c in range(8) if (r >= 4) == qr and (c >= 4) == qc]
            for qr in (False, True) for qc in (False, True)]
LEFT_OVER = [[cell for cell in q if cell not in KEEP] for q in QUARTERS]
OC_TOKENS = 1 + len(KEEP) + sum(1 for q in LEFT_OVER if q)
DOG_ROWS, DOG_COLS = span(BOXES[0][1], BOXES[0][3], 8), span(BOXES[0][0], BOXES[0][2], 8)


def text(s, size=30, color=INK, weight=None, font=None, **extra):
    kwargs = {"font_size": size, "color": color, **extra}
    if weight:
        kwargs["weight"] = weight
    if font:
        kwargs["font"] = font
    return Text(s, **kwargs)


def picture(image_id, height, box=None):
    """A Flickr8k photo (or one box of it) as an image mobject of the given height."""
    image = Image.open(IMAGES / image_id).convert("RGBA")
    if box is not None:
        w, h = image.size
        image = image.crop((round(box[0] * w), round(box[1] * h), round(box[2] * w), round(box[3] * h)))
    mob = ImageMobject(np.array(image))
    mob.scale_to_fit_height(height)
    return mob


def at(mob, fx, fy):
    """The scene point at fractions (fx, fy) of a photo, measured from its top-left corner."""
    left, right = mob.get_left()[0], mob.get_right()[0]
    top, bottom = mob.get_top()[1], mob.get_bottom()[1]
    return np.array([left + fx * (right - left), top - fy * (top - bottom), 0.0])


def frame_box(mob, box, color=ORANGE, width=4, dashed=False, fill=0.0):
    p1, p2 = at(mob, box[0], box[1]), at(mob, box[2], box[3])
    rect = Rectangle(width=p2[0] - p1[0], height=p1[1] - p2[1], stroke_color=color, stroke_width=width,
                     fill_color=color, fill_opacity=fill).move_to((p1 + p2) / 2)
    return DashedVMobject(rect, num_dashes=48) if dashed else rect


def cell_box(r, c):
    return (c / 8, r / 8, (c + 1) / 8, (r + 1) / 8)


def mesh(mob, color=BLUE, width=2.5):
    lines = VGroup()
    for k in range(1, 8):
        lines.add(Line(at(mob, k / 8, 0), at(mob, k / 8, 1), stroke_color=color, stroke_width=width))
        lines.add(Line(at(mob, 0, k / 8), at(mob, 1, k / 8), stroke_color=color, stroke_width=width))
    return lines


def box_tag(mob, box, label, score):
    tag = text(f"{label} {score:.2f}", 18, SURFACE, BOLD)
    plate = Rectangle(width=tag.width + 0.16, height=tag.height + 0.1, stroke_width=0, fill_color=ORANGE,
                      fill_opacity=1)
    group = VGroup(plate, tag)
    corner = at(mob, box[2], box[1]) if box[2] > 0.85 else at(mob, box[0], box[1])
    group.next_to(corner, UP, buff=0.02)
    if box[2] > 0.85:
        group.align_to(corner, RIGHT)
    else:
        group.align_to(corner, LEFT)
    return group


class CaptionBench(Scene):
    def setup(self):
        self.caption = None
        self.header = None
        self.caption_need = 0.0
        self.caption_shown = 0.0

    # --- small helpers -------------------------------------------------------------------------
    def now(self):
        return self.renderer.time

    def say(self, line, size=30):
        """Show a caption. read() later holds the frame until the caption has had its reading time."""
        new = text(line, size, INK_2)
        if new.width > 13.2:
            new.scale_to_fit_width(13.2)
        new.to_edge(DOWN, buff=0.45)
        anims = [FadeIn(new, shift=UP * 0.15)]
        if self.caption is not None:
            anims.append(FadeOut(self.caption))
        self.play(*anims, run_time=0.6)
        self.caption = new
        self.caption_shown = self.now()
        self.caption_need = READ_BASE + READ_PER_WORD * len(line.split())

    def read(self, extra=0.0):
        left = max(0.0, self.caption_need - (self.now() - self.caption_shown)) + extra * EXTRA_SCALE
        if left > 0:
            self.wait(left)

    def tell(self, line, extra=0.0, size=30):
        self.say(line, size)
        self.read(extra)

    def head(self, eyebrow, title):
        group = VGroup(text(eyebrow.upper(), 20, DIM, BOLD), text(title, 36, INK, BOLD)).arrange(DOWN, aligned_edge=LEFT,
                                                                                             buff=0.14)
        if group.width > 13:
            group.scale_to_fit_width(13)
        group.to_corner(UL, buff=0.5)
        if self.header is not None:
            self.play(FadeOut(self.header), run_time=0.25)
        self.play(FadeIn(group, shift=DOWN * 0.1), run_time=0.4)
        self.header = group

    def clear_stage(self, keep=()):
        gone = [m for m in self.mobjects if m not in keep and m is not self.caption and m is not self.header]
        if gone:
            self.play(*[FadeOut(m) for m in gone], run_time=0.6)

    # --- the film ------------------------------------------------------------------------------
    def construct(self):
        self.hook()
        self.blind_share()
        self.tests()
        self.panel()
        scene_photo = self.region_setup()
        self.deficit(scene_photo)
        axes_group = self.ladder()
        self.hybrid(axes_group)
        self.swap_result()
        self.ending()

    def hook(self):
        own = picture(IMAGE, 3.5).move_to(LEFT * 3.4 + UP * 0.75)
        donor = picture(DONOR_IMAGE, 3.5).move_to(RIGHT * 3.9 + UP * 0.75)
        label_own = text("its own photo", 22, DIM).next_to(own, UP, buff=0.15)
        label_donor = text("one of its five donor photos", 22, DIM).next_to(donor, UP, buff=0.15)
        caption = text(f"“{HOOK_CAPTION}”", 28, INK).next_to(own, DOWN, buff=0.25)
        who = text("written by decoder G", 18, DIM).next_to(caption, DOWN, buff=0.08)
        self.play(FadeIn(own), FadeIn(caption, shift=UP * 0.1), FadeIn(who), run_time=0.8)
        self.play(FadeIn(label_own), run_time=0.4)
        self.wait(2.2)
        self.play(FadeIn(donor), FadeIn(label_donor), run_time=0.7)
        self.wait(0.8)
        target = caption.copy().next_to(donor, DOWN, buff=0.25)
        overflow = max(0.0, target.get_right()[0] - 6.7)
        self.play(caption.animate(path_arc=-0.5).next_to(donor, DOWN, buff=0.25).shift(LEFT * overflow), FadeOut(who),
                  run_time=1.4)

        track = RoundedRectangle(corner_radius=0.08, width=6, height=0.32, stroke_color=DIM, stroke_width=1.5,
                                 fill_opacity=0).move_to(DOWN * 2.35 + LEFT * 0.4)
        level = ValueTracker(0.0)
        fill = always_redraw(lambda: Rectangle(width=max(0.001, 6 * level.get_value()), height=0.32, stroke_width=0,
                                               fill_color=INK, fill_opacity=0.9).align_to(track, LEFT).set_y(track.get_y()))
        number = always_redraw(lambda: text(f"{level.get_value():.2f}", 34, INK, font=MONO)
                               .next_to(track, RIGHT, buff=0.25))
        name = text("CLIPScore kept", 26, INK_2).next_to(track, LEFT, buff=0.3)
        self.add(track, fill, number, name)
        self.play(level.animate.set_value(BLIND["clipscore"]), run_time=2.0)
        self.tell(f"On a different photo, a caption keeps {BLIND['clipscore']:.0%} of its CLIPScore, on average.",
                  extra=1.0)
        fill.clear_updaters()
        number.clear_updaters()
        self.hook_bar = fill
        self.play(*[FadeOut(m) for m in (own, donor, label_own, label_donor, caption, track, number, name)],
                  run_time=0.6)

    def blind_share(self):
        self.head("Grounding gap", "Blind share: score on donor photos ÷ score on the own photo")
        order = sorted(NAMES, key=lambda k: -BLIND[k])
        bars = {}
        for i, key in enumerate(order):
            y = 1.55 - i * 0.6
            label = text(NAMES[key], 24, INK_2).move_to([-3.2, y, 0], aligned_edge=RIGHT)
            bar = Rectangle(width=max(0.001, 8 * BLIND[key]), height=0.36, stroke_width=0,
                            fill_color=INK if key == "clipscore" else INK_2, fill_opacity=0.9)
            bar.move_to([-3.0, y, 0], aligned_edge=LEFT)
            value = text(f"{BLIND[key]:.2f}", 22, INK, font=MONO).next_to(bar, RIGHT, buff=0.15)
            bars[key] = (label, bar, value)
        _, clip_bar, _ = bars["clipscore"]
        others = [k for k in order if k != "clipscore"]
        self.play(ReplacementTransform(self.hook_bar, clip_bar), FadeIn(bars["clipscore"][0]),
                  FadeIn(bars["clipscore"][2]), run_time=0.9)
        self.play(LaggedStart(*[GrowFromEdge(bars[k][1], LEFT) for k in others], lag_ratio=0.15),
                  LaggedStart(*[FadeIn(bars[k][0]) for k in others], lag_ratio=0.15),
                  LaggedStart(*[FadeIn(bars[k][2]) for k in others], lag_ratio=0.15), run_time=2.2)
        self.tell("The mean over 18 decoder runs on 200 photos, with five donor photos each.", extra=1.5)

        # A3, the turn: CLIPScore loses much of its score, yet it nearly always picks the right photo.
        dim = [m for k in others for m in bars[k]]
        self.play(*[m.animate.set_opacity(0.25) for m in dim], run_time=0.7)
        fact = VGroup(text("yet it prefers the own photo", 24, INK_2),
                      text(f"in {OWN['clipscore']:.3f} of pairs", 34, INK, BOLD)).arrange(DOWN, aligned_edge=LEFT,
                                                                                          buff=0.1)
        fact.to_edge(RIGHT, buff=0.6).set_y(clip_bar.get_y() - 1.3)
        self.play(FadeIn(fact, shift=LEFT * 0.2), Indicate(clip_bar, color=INK, scale_factor=1.04), run_time=1.0)
        self.wait(2.0)
        self.tell("The share follows each metric’s zero point, so it cannot rank metrics.", extra=1.5)
        self.tell("So we compare pairs instead: the metric must prefer the grounded side of each pair.", extra=0.5)
        self.clear_stage()

    def tests(self):
        """A4: one example for each pairwise test, the object swap on the real photo."""
        self.head("Three pairwise tests", "Test 1 of 3 · Own photo against a donor photo")
        own = picture(IMAGE, 2.6).move_to(LEFT * 3.0 + UP * 0.6)
        donor = picture(DONOR_IMAGE, 2.6).move_to(RIGHT * 3.0 + UP * 0.6)
        line = text(f"“{HOOK_CAPTION}”", 26, INK).move_to(DOWN * 1.65)
        marks = VGroup(text("should score higher", 22, INK).next_to(own, DOWN, buff=0.15),
                       text("should score lower", 22, DIM).next_to(donor, DOWN, buff=0.15))
        self.play(FadeIn(own), FadeIn(donor), FadeIn(line), run_time=0.8)
        self.play(FadeIn(marks), run_time=0.5)
        self.tell("The same caption on its own photo and on a donor photo.", extra=1.5)
        self.clear_stage()

        # Test 2: the object swap, on the real photo.
        self.head("Three pairwise tests", "Test 2 of 3 · Object swap: the dog becomes a girl")
        photo = picture(IMAGE, 3.9).move_to(LEFT * 2.9 + UP * 0.35)
        dog_box = frame_box(photo, BOXES[0])
        dog_tag = box_tag(photo, BOXES[0], LABELS[0], SCORES[0])
        self.play(FadeIn(photo), run_time=0.7)
        self.play(Create(dog_box), FadeIn(dog_tag), run_time=0.9)
        self.tell("The detector’s top box in this photo is the dog.", extra=0.8)

        donor = picture(SWAP_DONOR, 3.1).move_to(RIGHT * 4.6 + UP * 0.6)
        donor_box = DETECTIONS[SWAP_DONOR]["boxes"][0]
        girl_box = frame_box(donor, donor_box)
        girl_tag = box_tag(donor, donor_box, "person", DETECTIONS[SWAP_DONOR]["scores"][0])
        donor_label = text("donor photo", 20, DIM).next_to(donor, DOWN, buff=0.15)
        self.play(FadeIn(donor), FadeIn(donor_label), run_time=0.7)
        self.play(Create(girl_box), FadeIn(girl_tag), run_time=0.8)
        self.tell("A donor photo whose top box holds another class: here, a person.", extra=0.8)

        (r0, r1), (c0, c1) = DOG_ROWS, DOG_COLS
        block_box = (c0 / 8, r0 / 8, c1 / 8, r1 / 8)
        cells = mesh(photo, BLUE, 1.5).set_opacity(0.55)
        block = frame_box(photo, block_box, BLUE, 5)
        self.play(Create(cells), run_time=0.8)
        self.play(Create(block), run_time=0.6)
        count = (r1 - r0) * (c1 - c0)
        self.tell(f"Decoder G sees the photo as 64 grid cells. {count} of them lie under the dog box.", extra=0.8)

        crop = picture(SWAP_DONOR, 1, donor_box)
        crop.stretch_to_fit_width(girl_box.width).stretch_to_fit_height(girl_box.height).move_to(girl_box)
        self.add(crop)
        self.play(crop.animate.stretch_to_fit_width(block.width).stretch_to_fit_height(block.height)
                  .move_to(block), run_time=1.8)
        self.play(FadeOut(dog_tag), run_time=0.3)
        self.tell("Those cells get the girl’s box features, resized to fit. Every other cell stays.", extra=1.0)
        self.tell("The decoder sees features, not pixels. The picture draws the features as pixels.", extra=0.5)

        before = VGroup(text("before", 20, DIM), text(f"“{SWAP_BEFORE}”", 24, INK, t2w={"dog": BOLD}))
        after = VGroup(text("after", 20, DIM), text(f"“{SWAP_AFTER}”", 24, INK, t2w={"girl": BOLD}))
        for row in (before, after):
            row.arrange(RIGHT, buff=0.25, aligned_edge=DOWN)
        rows = VGroup(before, after).arrange(DOWN, aligned_edge=LEFT, buff=0.2)
        if rows.width > 13.2:
            rows.scale_to_fit_width(13.2)
        rows.to_edge(LEFT, buff=0.55).set_y(-2.35)
        self.play(FadeIn(before, shift=UP * 0.1), run_time=0.6)
        self.wait(2.5)
        self.play(FadeIn(after, shift=UP * 0.1), run_time=0.6)
        self.wait(3.5)
        self.tell("On this photo, a grounded metric should prefer the caption from before the swap.", extra=1.5)
        self.clear_stage()

        # Test 3: the role swap, a worked sentence (the test itself uses reference sentences).
        self.head("Three pairwise tests", "Test 3 of 3 · Role swap: the same words, the actors swapped")
        # Both sentences are laid out by Pango, so every glyph sits on its true baseline. Glyph slices
        # (spaces are not glyphs): "a"=0, man/dog=1:4, "chases"=4:10, "a"=10, dog/man=11:14.
        first = text("a man chases a dog", 44, INK, t2w={"man": BOLD, "dog": BOLD}).move_to(UP * 0.6)
        second = text("a dog chases a man", 44, INK, t2w={"man": BOLD, "dog": BOLD}).move_to(first)
        second.align_to(first, LEFT)
        self.play(FadeIn(first), run_time=0.6)
        self.wait(1.2)
        self.play(first[1:4].animate(path_arc=-1.2).become(second[11:14]),
                  first[11:14].animate(path_arc=-1.2).become(second[1:4]),
                  first[4:10].animate.become(second[4:10]), first[10].animate.become(second[10]),
                  first[0].animate.become(second[0]), run_time=1.6)
        note = text("a made-up sentence; the test uses 199 reference pairs from 94 photos", 22, DIM).move_to(DOWN * 0.7)
        self.play(FadeIn(note), run_time=0.5)
        self.tell("A grounded metric should prefer the sentence with the roles in the right order.", extra=1.5)
        self.clear_stage()

    def panel(self):
        self.head("Metric panel", "Three pairwise tests: how often does the metric prefer the grounded side?")
        columns = [("Own photo", "vs a donor photo", OWN), ("Object swap", "before vs after", OBJ),
                   ("Role swap", "actors swapped", ROLE_SWAP)]
        xs = [-0.55, 2.35, 5.25]
        table = []
        top = 1.45
        step = 0.56
        labels = VGroup(*[text(NAMES[k], 23, INK_2).move_to([-2.35, top - i * step, 0], aligned_edge=RIGHT)
                          for i, k in enumerate(TABLE_ORDER)])
        self.note = text("Own photo and object swap: 18 runs on 200 photos. Role swap: 199 reference pairs from "
                         "94 photos.", 19, DIM).to_edge(DOWN, buff=0.1)
        self.play(LaggedStart(*[FadeIn(m) for m in labels], lag_ratio=0.06), FadeIn(self.note), run_time=0.8)
        for (title, sub, values), x in zip(columns, xs):
            header = VGroup(text(title, 24, INK, BOLD), text(sub, 19, DIM)).arrange(DOWN, buff=0.06)
            header.move_to([x, top + 0.75, 0])
            best = max(TABLE_ORDER, key=lambda k: values[k])
            worst = min(TABLE_ORDER, key=lambda k: values[k])
            cells = VGroup()
            marks = VGroup()
            for i, key in enumerate(TABLE_ORDER):
                v = values[key]
                shade = interpolate_color(ManimColor("#242422"), ManimColor("#5f5d57"), max(0.0, (v - 0.5) / 0.5))
                box = RoundedRectangle(corner_radius=0.06, width=2.6, height=step * 0.86, stroke_width=0,
                                       fill_color=shade, fill_opacity=1).move_to([x, top - i * step, 0])
                num = text(f"{v:.3f}", 22, INK, font=MONO).move_to(box)
                cells.add(VGroup(box, num))
                if key == best:
                    marks.add(box.copy().set_fill(opacity=0).set_stroke(INK, 2.5),
                              text("best", 17, INK, BOLD).next_to(num, RIGHT, buff=0.22))
                if key == worst and title == "Role swap":
                    marks.add(text("lowest", 17, INK_2).next_to(num, RIGHT, buff=0.22))
            table.append(cells)
            self.play(FadeIn(header), LaggedStart(*[FadeIn(c, shift=DOWN * 0.08) for c in cells], lag_ratio=0.06),
                      run_time=1.2)
            self.play(Create(marks[0]), *[FadeIn(m) for m in marks[1:]], run_time=0.6)
            self.wait(2.0)
        self.tell("0.5 means blind to the change. Read each column on its own.", extra=1.5)
        self.say("CLIPScore wins the first test and is lowest on role swaps.")
        clip_row = TABLE_ORDER.index("clipscore")
        self.play(Indicate(table[0][clip_row][0], color="#8d8a84", scale_factor=1.06),
                  Indicate(table[2][clip_row][0], color="#8d8a84", scale_factor=1.06), run_time=1.4)
        self.read(1.5)
        self.tell("No metric wins all three.", extra=2.5, size=34)
        self.clear_stage()

    def region_setup(self):
        self.head("Region study", "Do detected objects help a caption decoder?")
        photo = picture(IMAGE, 4.5).move_to(LEFT * 2.75 + DOWN * 0.15)
        self.play(FadeIn(photo), run_time=0.7)
        self.tell("Back to the same photo. What does the decoder get to look at?", extra=0.5)
        lines = mesh(photo)
        side = VGroup(text("Grid decoder G", 26, INK, BOLD),
                      text("frozen DINOv2: 16 × 16 patches,", 22, INK_2),
                      text("pooled to 8 × 8 = 64 cells", 22, INK_2),
                      text("64 tokens", 26, BLUE, BOLD)).arrange(DOWN, aligned_edge=LEFT, buff=0.14)
        side.move_to(RIGHT * 4.55 + UP * 1.2)
        self.play(Create(lines), run_time=1.6)
        self.play(FadeIn(side, shift=LEFT * 0.1), run_time=0.6)
        self.tell("A frozen DINOv2 encoder turns the photo into a mesh of 64 grid cells.", extra=1.0)

        boxes, tags = VGroup(), VGroup()
        self.say("A COCO detector adds boxes: score at least 0.3, at most 16 per photo.")
        for box, label, score in zip(BOXES, LABELS, SCORES):
            rect, tag = frame_box(photo, box), box_tag(photo, box, label, score)
            boxes.add(rect)
            tags.add(tag)
            self.play(Create(rect), FadeIn(tag), run_time=0.8)
            self.wait(0.6)
        self.read(0.5)
        side2 = VGroup(text("Box decoder BG", 26, INK, BOLD),
                       text("RoIAlign pools the patches", 22, INK_2),
                       text("in each box into one token", 22, INK_2),
                       text(f"1 whole view + {len(BOXES)} boxes", 22, INK_2),
                       text(f"= {1 + len(BOXES)} tokens", 26, ORANGE, BOLD),
                       text(f"{TOKENS['BG']:.1f} tokens on average", 20, DIM)).arrange(DOWN, aligned_edge=LEFT,
                                                                                    buff=0.14)
        side2.next_to(side, DOWN, buff=0.5, aligned_edge=LEFT)
        if side2.get_right()[0] > 6.8:
            side2.shift(LEFT * (side2.get_right()[0] - 6.8))
        self.play(FadeIn(side2, shift=LEFT * 0.1), run_time=0.6)
        self.tell("BG sees the whole view plus one token per box: 5 tokens for this photo.", extra=2.0)
        self.play(FadeOut(side), FadeOut(side2), FadeOut(tags), run_time=0.5)
        group = Group(photo, lines, boxes)
        self.remove(photo, lines, boxes)
        self.add(group)
        return group

    def deficit(self, scene_photo):
        g, _ = cider("G")
        bg, _ = cider("BG")
        self.play(scene_photo.animate.scale(0.5).move_to(LEFT * 5.0 + DOWN * 0.3), run_time=0.8)
        base = DOWN * 2.0
        scale = 4.6
        bar_g = Rectangle(width=1.3, height=g * scale, stroke_width=0, fill_color=BLUE, fill_opacity=0.9)
        bar_bg = Rectangle(width=1.3, height=bg * scale, stroke_width=0, fill_color=ORANGE, fill_opacity=0.9)
        bar_g.move_to(base + LEFT * 0.6, aligned_edge=DOWN)
        bar_bg.move_to(base + RIGHT * 1.4, aligned_edge=DOWN)
        floor = Line(base + LEFT * 1.8, base + RIGHT * 2.6, stroke_color=DIM, stroke_width=2)
        tags = VGroup(text(f"G  {g:.3f}", 24, INK, font=MONO).next_to(bar_g, UP, buff=0.12),
                      text(f"BG  {bg:.3f}", 24, INK, font=MONO).next_to(bar_bg, UP, buff=0.12),
                      text("64 cells", 20, DIM).next_to(bar_g, DOWN, buff=0.12),
                      text("~7.4 tokens", 20, DIM).next_to(bar_bg, DOWN, buff=0.12))
        axis_name = text("CIDEr-D, greedy, mean of 3 seeds", 20, DIM).next_to(floor, DOWN, buff=0.55)
        self.play(Create(floor), GrowFromEdge(bar_g, DOWN), GrowFromEdge(bar_bg, DOWN), run_time=1.2)
        self.play(FadeIn(tags), FadeIn(axis_name), run_time=0.5)
        diff = VGroup(text("BG − G", 28, INK, BOLD), text(interval("BG - G"), 24, INK, font=MONO))
        diff.arrange(DOWN, buff=0.12).move_to(RIGHT * 4.75 + UP * 0.6)
        if diff.width > 4.2:
            diff.scale_to_fit_width(4.2)
        diff_note = text("95% image bootstrap interval", 18, DIM).next_to(diff, DOWN, buff=0.15)
        self.play(FadeIn(diff), FadeIn(diff_note), run_time=0.6)
        self.tell("Boxes scored lower than the grid.", extra=1.5)
        self.tell("But BG also sees far fewer tokens. Is it the boxes, or the count?", extra=1.5)
        self.clear_stage(keep=(scene_photo,))
        self.play(FadeOut(scene_photo), run_time=0.4)

    def make_axes(self):
        lo, hi = math.log10(4), math.log10(80)
        axes = Axes(x_range=[lo, hi, 1], y_range=[0.58, 0.74, 0.04], x_length=9.2, y_length=4.0, tips=False,
                    axis_config={"color": DIM, "stroke_width": 2, "include_ticks": False})
        axes.move_to(DOWN * 0.2 + RIGHT * 0.7)
        ticks = VGroup()
        for t in (5, 10, 20, 40, 65):
            ticks.add(text(str(t), 20, INK_2).next_to(axes.c2p(math.log10(t), 0.58), DOWN, buff=0.15))
        for v in (0.60, 0.64, 0.68, 0.72):
            ticks.add(text(f"{v:.2f}", 20, INK_2, font=MONO).next_to(axes.c2p(lo, v), LEFT, buff=0.15))
            ticks.add(DashedLine(axes.c2p(lo, v), axes.c2p(hi, v), stroke_color="#2e2d2b", stroke_width=1,
                                 dash_length=0.08))
        names = VGroup(text("visual tokens per image (log scale)", 20, DIM).next_to(axes, DOWN, buff=0.5),
                       text("CIDEr-D, greedy", 20, DIM).next_to(axes, UP, buff=0.1).align_to(axes, LEFT))
        return axes, VGroup(ticks, names)

    def point(self, axes, arm, color, shape="dot"):
        y, sd = cider(arm)
        x = math.log10(TOKENS[arm])
        whisker = Line(axes.c2p(x, y - sd), axes.c2p(x, y + sd), stroke_color=color, stroke_width=2)
        if shape == "dot":
            mark = Dot(axes.c2p(x, y), radius=0.1, color=color)
        elif shape == "diamond":
            mark = Square(0.2, fill_color=color, fill_opacity=1, stroke_width=0).rotate(math.pi / 4).move_to(axes.c2p(x, y))
        else:
            mark = Square(0.2, fill_color=color, fill_opacity=1, stroke_width=0).move_to(axes.c2p(x, y))
        return VGroup(whisker, mark)

    def ladder(self):
        self.head("Token ladder", "Uniform tiles: the same pipeline, only the token count changes")
        axes, decor = self.make_axes()
        self.play(Create(axes), FadeIn(decor), run_time=1.0)
        tiles = [("GR4", "4 tiles"), ("GR16", "16 tiles"), ("GR", "64 cells")]
        points = VGroup(*[self.point(axes, a, BLUE) for a, _ in tiles])
        line = VGroup(*[Line(points[i][1].get_center(), points[i + 1][1].get_center(), stroke_color=BLUE, stroke_width=3)
                        for i in range(2)])
        tags = VGroup(*[text(f"{name}  {cider(a)[0]:.3f}", 20, INK).next_to(p[1], DOWN + RIGHT, buff=0.08)
                        for (a, name), p in zip(tiles, points)])
        self.say("Average the grid into 4, 16, or 64 tiles. Nothing else changes.")
        for i in range(3):
            anims = [FadeIn(points[i], scale=0.6), FadeIn(tags[i])]
            if i:
                anims.append(Create(line[i - 1]))
            self.play(*anims, run_time=0.9)
            self.wait(0.5)
        self.read(0.5)
        self.tell(f"More tokens, better captions. GR4 − GR = {interval('GR4 - GR')}.", extra=1.5)
        bg = self.point(axes, "BG", ORANGE, "diamond")
        bg_tag = text(f"BG  {cider('BG')[0]:.3f}", 20, INK, BOLD).next_to(bg[1], UP + LEFT, buff=0.1)
        self.play(FadeIn(bg, shift=DOWN * 0.6), FadeIn(bg_tag), run_time=1.0)
        self.tell("BG, with about 7.4 tokens, lands between 4 and 16 tiles.", extra=1.0)
        self.tell("The box deficit tracks the token count.", extra=2.0, size=32)
        group = VGroup(axes, decor, points, line, tags, bg, bg_tag)
        self.play(FadeOut(group), run_time=0.6)
        return group

    def hybrid(self, axes_group):
        self.head("Hybrid arm OC", "Let the boxes choose which grid cells stay fine")
        photo = picture(IMAGE, 4.5).move_to(LEFT * 2.75 + DOWN * 0.15)
        lines = mesh(photo, BLUE, 1.5).set_opacity(0.6)
        boxes = VGroup(*[frame_box(photo, b) for b in BOXES])
        self.play(FadeIn(photo), FadeIn(lines), FadeIn(boxes), run_time=0.8)
        self.tell("Same photo, same 64 cells, same four boxes.", extra=0.5)

        join = joining_box(BOXES[0], BOXES[1])
        join_rect = frame_box(photo, join, INK, 3, dashed=True)
        join_words = text("box joining the top two: the man and his dog", 20, INK)
        join_tag = VGroup(Rectangle(width=join_words.width + 0.2, height=join_words.height + 0.14, stroke_width=0,
                                    fill_color=SURFACE, fill_opacity=0.85), join_words)
        join_tag.next_to(join_rect, UP, buff=0.06).align_to(join_rect, LEFT)
        self.play(Create(join_rect), FadeIn(join_tag), run_time=1.0)
        self.tell("OC also adds the box that joins the top two boxes, where they interact.", extra=1.0)

        kept = VGroup(*[frame_box(photo, cell_box(r, c), AQUA, 1.5, fill=0.45) for r, c in sorted(KEEP)])
        self.say("Cells under any of these boxes stay as they are.")
        self.play(LaggedStart(*[FadeIn(k) for k in kept], lag_ratio=0.03), run_time=1.4)
        self.read(1.0)

        shade, means = VGroup(), VGroup()
        for cells in LEFT_OVER:
            if not cells:
                continue
            for r, c in cells:
                shade.add(frame_box(photo, cell_box(r, c), SURFACE, 0, fill=0.62))
            corner = max(cells, key=lambda rc: (rc[0] - 3.5) ** 2 + (rc[1] - 3.5) ** 2)
            chip = Square(0.32, fill_color=BLUE, fill_opacity=1, stroke_color=INK, stroke_width=1.5)
            means.add(chip.move_to(at(photo, (corner[1] + 0.5) / 8, (corner[0] + 0.5) / 8)))
        self.say("The rest of each quarter becomes one mean token. Box features are not used.")
        self.play(FadeIn(shade), FadeOut(join_tag), run_time=0.9)
        self.play(LaggedStart(*[FadeIn(m, scale=1.6) for m in means], lag_ratio=0.25), run_time=1.0)
        self.read(1.0)
        count = VGroup(text("this photo", 20, DIM),
                       text(f"1 whole view + {len(KEEP)} cells + {len(means)} means", 24, INK),
                       text(f"= {OC_TOKENS} tokens", 34, AQUA, BOLD),
                       text(f"OC averages {TOKENS['OC']:.0f} tokens; GR uses {TOKENS['GR']}.", 22, INK_2))
        count.arrange(DOWN, aligned_edge=LEFT, buff=0.18).move_to(RIGHT * 4.3 + DOWN * 0.1)
        self.play(LaggedStart(*[FadeIn(c, shift=LEFT * 0.1) for c in count], lag_ratio=0.35), run_time=1.3)
        self.wait(4.0)
        self.clear_stage()

        # B6: the payoff on the ladder.
        self.head("Result", "OC against the full grid")
        self.play(FadeIn(axes_group), run_time=0.7)
        axes = axes_group[0]
        tile_tags, bg_point, bg_tag = axes_group[4], axes_group[5], axes_group[6]
        self.play(tile_tags[0].animate.set_opacity(0.3), tile_tags[1].animate.set_opacity(0.3),
                  bg_point.animate.set_opacity(0.3), bg_tag.animate.set_opacity(0.3), run_time=0.5)
        oc = self.point(axes, "OC", AQUA, "square")
        oc_tag = text(f"OC  {cider('OC')[0]:.3f}", 20, INK, BOLD).next_to(oc[1], UP + LEFT, buff=0.1)
        self.play(FadeIn(oc, shift=DOWN * 0.6), FadeIn(oc_tag), run_time=1.0)
        self.tell(f"OC: {cider('OC')[0]:.3f} with {TOKENS['OC']:.0f} tokens. "
                  f"GR: {cider('GR')[0]:.3f} with {TOKENS['GR']}.", extra=1.0)
        self.tell(f"OC − GR = {interval('OC - GR')}", extra=1.5)
        gr = cider("GR")[0]
        _, (low, high) = contrast("OC - GR")
        x = math.log10(TOKENS["OC"]) + 0.09  # between OC and GR, clear of the OC label
        band = Line(axes.c2p(x, gr + low), axes.c2p(x, min(gr + high, 0.74)), stroke_color=AQUA, stroke_width=6)
        band_tag = text("GR + interval of OC − GR", 18, INK_2).next_to(band.get_top(), LEFT, buff=0.15)
        limit = DashedLine(axes.c2p(math.log10(4), gr - 0.04), axes.c2p(math.log10(80), gr - 0.04),
                           stroke_color=INK, stroke_width=2, dash_length=0.12)
        limit_tag = text("claim limit: GR − 0.04", 18, INK).next_to(limit, DOWN, buff=0.08).align_to(limit, RIGHT)
        self.play(Create(band), FadeIn(band_tag), run_time=0.9)
        self.play(Create(limit), FadeIn(limit_tag), run_time=0.9)
        self.tell("Our claim, fixed before training: OC is at most 0.04 lower.", extra=1.0)
        self.tell(f"That needs the lower end above −0.04. It was {signed(low)}, so the claim does not hold.",
                  extra=2.5)
        self.play(*[FadeOut(m) for m in (axes_group, oc, oc_tag, band, band_tag, limit, limit_tag)], run_time=0.6)

    def swap_result(self):
        """C1: how often each decoder names the swapped-in object (probe N1, top box)."""
        self.head("Object swap, all photos", "Does the caption name the swapped-in object?")
        self.say("We predicted that box decoders would follow the swap more often.")
        rows = [("P", "grid", BLUE), ("C", "grid", BLUE), ("G", "grid", BLUE),
                ("BC", "boxes", ORANGE), ("BG", "boxes", ORANGE), ("BGK", "boxes", ORANGE),
                ("GR4", "4 tiles", BLUE), ("GR", "64 cells", BLUE), ("OC", "hybrid", AQUA)]
        bars = {}
        for i, (arm, kind, color) in enumerate(rows):
            y = 1.75 - i * 0.48 - (0.18 if i >= 3 else 0) - (0.18 if i >= 6 else 0)
            label = text(f"{arm}  {kind}", 22, INK_2).move_to([-2.6, y, 0], aligned_edge=RIGHT)
            bar = Rectangle(width=max(0.001, 9 * ADOPTED[arm]), height=0.32, stroke_width=0, fill_color=color,
                            fill_opacity=0.9).move_to([-2.4, y, 0], aligned_edge=LEFT)
            value = text(f"{ADOPTED[arm]:.2f}", 20, INK, font=MONO).next_to(bar, RIGHT, buff=0.12)
            bars[arm] = VGroup(label, bar, value)
        groups = (("P", "C", "G"), ("BC", "BG", "BGK"), ("GR4", "GR", "OC"))
        self.play(LaggedStart(*[FadeIn(bars[a][0], shift=RIGHT * 0.1) for a, _, _ in rows], lag_ratio=0.12),
                  run_time=1.4)
        self.read(0.5)
        for group in groups:
            self.play(LaggedStart(*[GrowFromEdge(bars[a][1], LEFT) for a in group], lag_ratio=0.2),
                      LaggedStart(*[FadeIn(bars[a][2]) for a in group], lag_ratio=0.2), run_time=1.2)
            self.wait(1.0)
        low_grid = min(ADOPTED[a] for a in ("P", "C", "G"))
        high_grid = max(ADOPTED[a] for a in ("P", "C", "G"))
        low_box = min(ADOPTED[a] for a in ("BC", "BG", "BGK"))
        high_box = max(ADOPTED[a] for a in ("BC", "BG", "BGK"))
        self.tell(f"The opposite held: grid decoders {low_grid:.0%} to {high_grid:.0%}, "
                  f"box decoders {low_box:.0%} to {high_box:.0%}.", extra=1.5)
        self.say(f"GR4, with 5 tokens, follows the swap in {ADOPTED['GR4']:.0%}, like the box decoders. "
                 f"The token count again.")
        self.play(Indicate(bars["GR4"][1], color=INK, scale_factor=1.05), run_time=1.2)
        self.read(1.5)
        self.tell(f"One caveat: grid decoders get a bigger edit. The top box covers "
                  f"{N1['mean_grid_cells_replaced']:.1f} of 64 cells on average.", extra=1.5, size=28)
        self.clear_stage()

    def ending(self):
        if self.caption is not None:
            self.play(FadeOut(self.caption), run_time=0.3)
            self.caption = None
        self.head("Limits", "What these numbers do not show")
        lines = VGroup(text("Exploratory: every number uses 200 photos the team has seen.", 28, INK),
                       text("The sealed 1,000-photo test set has not been run.", 28, INK),
                       text("Three seeds per arm. 120 intervals with no correction.", 28, INK_2))
        lines.arrange(DOWN, aligned_edge=LEFT, buff=0.35).move_to(UP * 0.5)
        self.play(LaggedStart(*[FadeIn(m, shift=UP * 0.1) for m in lines], lag_ratio=0.5), run_time=2.0)
        self.wait(5.0)
        credit = text("Photos: Flickr8k (Hodosh, Young and Hockenmaier, 2013), shown for class use only.", 20, DIM)
        repo = text("github.com/jhunter11/cse434-fp", 30, AQUA, font=MONO)
        VGroup(repo, credit).arrange(DOWN, buff=0.3).move_to(DOWN * 1.7)
        self.play(FadeIn(repo), FadeIn(credit), run_time=0.7)
        self.wait(4.0)
        self.play(*[FadeOut(m) for m in self.mobjects], run_time=1.0)
