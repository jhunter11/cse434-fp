"""CaptionBench explainer: a silent film of about 90 seconds in the 3Blue1Brown manner.

Render with Manim Community 0.22.1 from the repository root. No LaTeX is needed.

    manim -r 1920,1080 --frame_rate 30 docs/video/captionbench_explainer.py CaptionBench

Intent: the viewer leaves knowing two things. No caption metric wins all three grounding tests.
Detected boxes cost score because they cut the number of visual tokens, and a hybrid that uses the
boxes to choose which grid cells stay fine scores like the full grid with fewer tokens. Every result
is exploratory: it uses 200 images the team has seen.

Every number on screen is read from results/ and checked against the report with asserts. The two
token averages (BG 7.39, OC 43.0) come from docs/region-study.md, as in scripts/make_final_figures.py.
The example image, its boxes and its caption are made up. No Flickr8k photo or caption appears.

Shots. The camera is one fixed 2D frame. Each shot names its framing and the reason for the cut.
  S1 HOOK    0-7 s   Medium. Image A with a caption. The caption slides to image B; a meter fills to 0.61.
                     Reason: the strangest fact first, a score that survives the wrong image.
  S2 BLIND   7-16 s  Wide. The meter becomes one of seven bars. Reason: one meter cannot show
                     that the share differs by metric.
  S3 TURN    16-24 s The other bars dim; 0.973 appears. Deliberate hold 1.5 s.
                     Reason: the paradox shows why the ratio cannot rank metrics.
  S4 PANEL   24-41 s Wide table; columns arrive one by one. Deliberate hold on "no metric wins".
                     Reason: pairwise tests share one zero point (0.5), so they can compare metrics.
  S5 GRID    41-49 s Medium on one image: grey cells turn blue, orange boxes land.
                     Reason: the second question needs the decoder's input, a new picture.
  S6 DEFICIT 49-56 s Two bars from zero, G and BG. Reason: the deficit before its cause.
  S7 LADDER  56-69 s Axes; tile points draw left to right; BG lands between 4 and 16 tiles.
                     Reason: uniform tiles separate the token count from the choice of regions.
  S8 HYBRID  69-80 s The grid returns: box cells turn aqua, the rest of each quarter becomes one mean.
                     Reason: shows how OC uses boxes, which the ladder cannot.
  S9 RESULT  80-89 s The ladder returns; OC lands beside GR; the claim rule. Deliberate hold.
  S10 END    89-95 s Limits and the repository. Reason: the frame for every number before it.

Colour meanings, fixed for the whole film: ink tones for metrics; blue for grid cells and uniform
tiles; orange for detected boxes; aqua for the hybrid OC and the cells it keeps fine.
"""
import json
import math
from pathlib import Path

from manim import (BOLD, DOWN, LEFT, RIGHT, UL, UP, Axes, Create, DashedLine, Dot,
                   FadeIn, FadeOut, GrowFromEdge, Indicate, LaggedStart, Line, Rectangle, ReplacementTransform,
                   RoundedRectangle, Scene, Square, Text, ValueTracker, VGroup, always_redraw, config, interpolate_color,
                   ManimColor)

ROOT = Path(__file__).resolve().parents[2]

SURFACE = "#1a1a19"
INK = "#f0efec"
INK_2 = "#b9b7b1"
DIM = "#6f6d68"
BLUE = "#3987e5"
ORANGE = "#d95926"
AQUA = "#199e70"
MONO = "Consolas"
config.background_color = SURFACE
Text.set_default(font="Segoe UI")


def load(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


PANEL = load("results/metric-panel/metric-panel.json")
ROLE = load("results/metric-panel/role-swap.json")["summary"]
STUDY = load("results/region-study/region-study.json")

NAMES = {"bertscore_f1": "BERTScore F1", "clipscore": "CLIPScore", "meteor": "METEOR", "sbert_cosine": "Sentence embedding",
         "bleu4_sentence": "BLEU-4", "nli_entailment": "NLI entailment", "cider_d": "CIDEr-D"}
TABLE_ORDER = ["bleu4_sentence", "meteor", "cider_d", "clipscore", "bertscore_f1", "sbert_cosine", "nli_entailment"]
BLIND = {k: PANEL["blind_share"][k]["all decoders"] for k in NAMES}
OWN = {k: PANEL["summary"]["own_image_preference"]["all decoders"][k]["value"] for k in NAMES}
OBJ = {k: PANEL["summary"]["object_swap_preference"]["all decoders"][k]["value"] for k in NAMES}
ROLE_SWAP = {k: ROLE[k]["prefers_original"] for k in NAMES}
TOKENS = {"GR4": 5, "GR16": 17, "GR": 65, "G": 64, "BG": 7.39, "OC": 43.0}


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

# The made-up example image: three detector boxes [x1, y1, x2, y2] in score order.
BOXES = [(0.14, 0.30, 0.55, 0.86), (0.62, 0.18, 0.86, 0.45), (0.70, 0.60, 0.92, 0.88)]


def span(low, high, size):
    """Cells whose centers lie in [low, high], as in captionbench.custom.probes.covered_cells."""
    first = max(0, math.ceil(low * size - 0.5))
    last = min(size, math.floor(high * size - 0.5) + 1)
    if last <= first:
        first = min(size - 1, int((low + high) / 2 * size))
        last = first + 1
    return first, last


def oc_mask(boxes, size=8):
    """The OC rule of captionbench.custom.region_data.object_cell_mask, with the joining box."""
    boxes = list(boxes)
    if len(boxes) >= 2:
        a, b = boxes[0], boxes[1]
        boxes.append((min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])))
    keep = set()
    for x1, y1, x2, y2 in boxes:
        r0, r1 = span(y1, y2, size)
        c0, c1 = span(x1, x2, size)
        keep |= {(r, c) for r in range(r0, r1) for c in range(c0, c1)}
    return keep


KEEP = oc_mask(BOXES)
QUARTERS = [[(r, c) for r in range(8) for c in range(8) if (r >= 4) == qr and (c >= 4) == qc]
            for qr in (False, True) for qc in (False, True)]
LEFT_OVER = [[cell for cell in q if cell not in KEEP] for q in QUARTERS]
OC_TOKENS = 1 + len(KEEP) + sum(1 for q in LEFT_OVER if q)
assert 5 <= OC_TOKENS <= 65


def text(s, size=30, color=INK, weight=None, font=None):
    kwargs = {"font_size": size, "color": color}
    if weight:
        kwargs["weight"] = weight
    if font:
        kwargs["font"] = font
    return Text(s, **kwargs)


def photo(pattern, side=0.44):
    """An 8 x 8 stand-in for a photo: grey cells, darker where an 'object' sits."""
    cells = VGroup()
    for r in range(8):
        for c in range(8):
            shade = pattern(r, c)
            sq = Square(side_length=side * 0.94, stroke_width=0, fill_opacity=1,
                        fill_color=interpolate_color(ManimColor("#2c2b29"), ManimColor("#8d8a84"), shade))
            sq.move_to([(c - 3.5) * side, (3.5 - r) * side, 0])
            cells.add(sq)
    return cells


def scene_a(r, c):
    sky = 0.85 - 0.06 * r
    blob = math.exp(-((r - 4.6) ** 2 + (c - 2.6) ** 2) / 3.0)
    ball = math.exp(-((r - 2.2) ** 2 + (c - 5.8) ** 2) / 1.2)
    return max(0.05, min(1.0, sky - 0.75 * blob - 0.5 * ball))


def scene_b(r, c):
    wall = 0.25 if c in (2, 3) else 0.7
    return max(0.05, min(1.0, wall + 0.04 * r - 0.3 * math.exp(-((r - 6) ** 2 + (c - 6) ** 2) / 2)))


class CaptionBench(Scene):
    def setup(self):
        self.caption = None
        self.header = None

    # --- small helpers -------------------------------------------------------------------------
    def say(self, line, wait=0.0, size=28):
        new = text(line, size, INK_2)
        if new.width > 13:
            new.scale_to_fit_width(13)
        new.to_edge(DOWN, buff=0.45)
        anims = [FadeIn(new, shift=UP * 0.15)]
        if self.caption is not None:
            anims.append(FadeOut(self.caption))
        self.play(*anims, run_time=0.6)
        self.caption = new
        if wait:
            self.wait(wait)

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
            self.play(*[FadeOut(m) for m in gone], run_time=0.5)

    # --- the film ------------------------------------------------------------------------------
    def construct(self):
        self.hook()
        self.blind_share()
        self.panel()
        grid, boxes = self.region_setup()
        self.deficit(grid, boxes)
        axes_group = self.ladder()
        self.hybrid(grid, boxes, axes_group)
        self.ending()

    def hook(self):
        image_a = photo(scene_a).move_to(LEFT * 3.6 + UP * 0.6)
        image_b = photo(scene_b).move_to(RIGHT * 3.6 + UP * 0.6)
        label_a = text("its own image", 22, DIM).next_to(image_a, UP, buff=0.2)
        label_b = text("a different image", 22, DIM).next_to(image_b, UP, buff=0.2)
        caption = text("“a dog runs across the grass”", 28, INK).next_to(image_a, DOWN, buff=0.3)
        self.play(FadeIn(image_a), FadeIn(caption, shift=UP * 0.1), run_time=0.7)
        self.play(FadeIn(label_a), FadeIn(image_b), FadeIn(label_b), run_time=0.6)
        self.play(caption.animate(path_arc=-0.6).next_to(image_b, DOWN, buff=0.3), run_time=1.2)

        track = RoundedRectangle(corner_radius=0.08, width=6, height=0.32, stroke_color=DIM, stroke_width=1.5,
                                 fill_opacity=0).move_to(DOWN * 2.35)
        level = ValueTracker(0.0)
        fill = always_redraw(lambda: Rectangle(width=max(0.001, 6 * level.get_value()), height=0.32, stroke_width=0,
                                               fill_color=INK, fill_opacity=0.9).align_to(track, LEFT).set_y(track.get_y()))
        number = always_redraw(lambda: text(f"{level.get_value():.2f}", 34, INK, font=MONO)
                               .next_to(track, RIGHT, buff=0.25))
        name = text("CLIPScore kept", 26, INK_2).next_to(track, LEFT, buff=0.3)
        self.add(track, fill, number, name)
        self.play(level.animate.set_value(BLIND["clipscore"]), run_time=1.6)
        self.say(f"On a different image, CLIPScore keeps {BLIND['clipscore']:.0%} of its score.", wait=1.2)
        fill.clear_updaters()
        number.clear_updaters()
        self.hook_bar = fill
        self.play(*[FadeOut(m) for m in (image_a, image_b, label_a, label_b, caption, track, number, name)], run_time=0.5)

    def blind_share(self):
        self.head("Grounding gap", "Blind share: score on donor images ÷ score on the own image")
        order = sorted(NAMES, key=lambda k: -BLIND[k])
        rows = VGroup()
        bars = {}
        for i, key in enumerate(order):
            y = 1.55 - i * 0.6
            label = text(NAMES[key], 24, INK_2).move_to([-3.2, y, 0], aligned_edge=RIGHT)
            bar = Rectangle(width=max(0.001, 8 * BLIND[key]), height=0.36, stroke_width=0,
                            fill_color=INK if key == "clipscore" else INK_2, fill_opacity=0.9)
            bar.move_to([-3.0, y, 0], aligned_edge=LEFT)
            value = text(f"{BLIND[key]:.2f}", 22, INK, font=MONO).next_to(bar, RIGHT, buff=0.15)
            bars[key] = (label, bar, value)
            rows.add(label, bar, value)
        _, clip_bar, _ = bars["clipscore"]
        others = [k for k in order if k != "clipscore"]
        self.play(ReplacementTransform(self.hook_bar, clip_bar), FadeIn(bars["clipscore"][0]),
                  FadeIn(bars["clipscore"][2]), run_time=0.9)
        self.play(LaggedStart(*[GrowFromEdge(bars[k][1], LEFT) for k in others], lag_ratio=0.12),
                  LaggedStart(*[FadeIn(bars[k][0]) for k in others], lag_ratio=0.12),
                  LaggedStart(*[FadeIn(bars[k][2]) for k in others], lag_ratio=0.12), run_time=1.8)
        self.say("Mean of 18 decoder runs on 200 images, five donor images each.", wait=1.6)

        # S3, the turn: CLIPScore loses most of its score, yet it nearly always picks the right image.
        dim = [m for k in others for m in bars[k]]
        self.play(*[m.animate.set_opacity(0.25) for m in dim], run_time=0.6)
        fact = VGroup(text("yet it prefers the own image", 24, INK_2),
                      text(f"in {OWN['clipscore']:.3f} of pairs", 34, INK, BOLD)).arrange(DOWN, aligned_edge=LEFT,
                                                                                          buff=0.1)
        fact.to_edge(RIGHT, buff=0.6).set_y(clip_bar.get_y() - 1.3)
        self.play(FadeIn(fact, shift=LEFT * 0.2), Indicate(clip_bar, color=INK, scale_factor=1.04), run_time=0.9)
        self.say("The share follows each metric’s zero point, so it cannot rank metrics.", wait=1.8)
        self.clear_stage()

    def panel(self):
        self.head("Metric panel", "Three pairwise tests: how often does the metric prefer the grounded side?")
        columns = [("Own image", "vs a donor image", OWN), ("Object swap", "before vs after", OBJ),
                   ("Role swap", "actors swapped", ROLE_SWAP)]
        xs = [-0.55, 2.35, 5.25]
        table = []
        top = 1.45
        step = 0.56
        labels = VGroup(*[text(NAMES[k], 23, INK_2).move_to([-2.35, top - i * step, 0], aligned_edge=RIGHT)
                          for i, k in enumerate(TABLE_ORDER)])
        self.note = text("Own image and object swap: 18 runs on 200 images. Role swap: 199 reference pairs from "
                         "94 images.", 19, DIM).to_edge(DOWN, buff=0.1)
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
                      run_time=1.1)
            self.play(Create(marks[0]), *[FadeIn(m) for m in marks[1:]], run_time=0.6)
            self.wait(0.9)
        self.say("0.5 means blind to the change. CLIPScore wins the first test and is lowest on role swaps.")
        clip_row = TABLE_ORDER.index("clipscore")
        self.play(Indicate(table[0][clip_row][0], color="#8d8a84", scale_factor=1.06),
                  Indicate(table[2][clip_row][0], color="#8d8a84", scale_factor=1.06), run_time=1.2)
        self.wait(0.8)
        self.say("No metric wins all three.", wait=1.6, size=32)
        self.clear_stage()

    def region_setup(self):
        self.head("Region study", "Do detected objects help a caption decoder?")
        side = 0.5
        grid = photo(scene_a, side).move_to(LEFT * 3.3 + DOWN * 0.35)
        self.play(FadeIn(grid), run_time=0.6)
        self.say("A frozen DINOv2 encoder gives each image 64 grid cells.")
        blues = [cell.copy().set_fill(BLUE, opacity=0.35 + 0.6 * (1 - scene_a(i // 8, i % 8)))
                 for i, cell in enumerate(grid)]
        self.play(LaggedStart(*[cell.animate.set_fill(b.get_fill_color(), b.get_fill_opacity())
                                for cell, b in zip(grid, blues)], lag_ratio=0.01), run_time=1.0)
        self.wait(0.8)
        origin = grid.get_center()

        def frac(fx, fy):
            return origin + RIGHT * (fx - 0.5) * 8 * side + UP * (0.5 - fy) * 8 * side

        boxes = VGroup()
        for x1, y1, x2, y2 in BOXES:
            rect = Rectangle(width=(x2 - x1) * 8 * side, height=(y2 - y1) * 8 * side, stroke_color=ORANGE,
                             stroke_width=4, fill_opacity=0)
            rect.move_to((frac(x1, y1) + frac(x2, y2)) / 2)
            boxes.add(rect)
        self.say("A COCO detector adds boxes: a median of 4 per image, cut off at 16.")
        self.play(LaggedStart(*[Create(b) for b in boxes], lag_ratio=0.3), run_time=1.2)
        legend = VGroup(
            VGroup(Square(0.28, fill_color=BLUE, fill_opacity=0.9, stroke_width=0), text("G: 64 grid cells", 24)),
            VGroup(Square(0.28, stroke_color=ORANGE, stroke_width=4), text("BG: 1 whole view + its boxes", 24)),
        )
        for row in legend:
            row.arrange(RIGHT, buff=0.25)
        legend.arrange(DOWN, aligned_edge=LEFT, buff=0.35).move_to(RIGHT * 3.4 + UP * 0.4)
        self.play(LaggedStart(*[FadeIn(r, shift=LEFT * 0.15) for r in legend], lag_ratio=0.4), run_time=0.9)
        self.wait(0.8)
        self.region_legend = legend
        return grid, boxes

    def deficit(self, grid, boxes):
        g, _ = cider("G")
        bg, _ = cider("BG")
        self.play(FadeOut(self.region_legend), VGroup(grid, boxes).animate.scale(0.55).move_to(LEFT * 5.0 + DOWN * 0.3),
                  run_time=0.7)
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
        tags[2:].shift(DOWN * 0.02)
        axis_name = text("CIDEr-D, greedy, mean of 3 seeds", 20, DIM).next_to(floor, DOWN, buff=0.55)
        self.play(Create(floor), GrowFromEdge(bar_g, DOWN), GrowFromEdge(bar_bg, DOWN), run_time=1.0)
        self.play(FadeIn(tags), FadeIn(axis_name), run_time=0.5)
        diff = VGroup(text("BG − G", 28, INK, BOLD), text(interval("BG - G"), 24, INK, font=MONO))
        diff.arrange(DOWN, buff=0.12).move_to(RIGHT * 4.75 + UP * 0.6)
        if diff.width > 4.2:
            diff.scale_to_fit_width(4.2)
        diff_note = text("95% image bootstrap interval", 18, DIM).next_to(diff, DOWN, buff=0.15)
        self.play(FadeIn(diff), FadeIn(diff_note), run_time=0.6)
        self.say("Boxes scored lower. But BG also sees far fewer tokens. Is it the boxes or the count?", wait=1.8)
        self.clear_stage(keep=(grid, boxes))
        self.play(FadeOut(grid), FadeOut(boxes), run_time=0.3)
        pair = VGroup(grid, boxes)
        pair.scale(1 / 0.55)
        pair.shift(LEFT * 3.3 + DOWN * 0.35 - grid.get_center())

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
        self.head("Token ladder", "Uniform tiles: same pipeline, only the token count changes")
        axes, decor = self.make_axes()
        self.play(Create(axes), FadeIn(decor), run_time=0.9)
        tiles = [("GR4", "4 tiles"), ("GR16", "16 tiles"), ("GR", "64 cells")]
        points = VGroup(*[self.point(axes, a, BLUE) for a, _ in tiles])
        line = VGroup(*[Line(points[i][1].get_center(), points[i + 1][1].get_center(), stroke_color=BLUE, stroke_width=3)
                        for i in range(2)])
        tags = VGroup(*[text(f"{name}  {cider(a)[0]:.3f}", 20, INK).next_to(p[1], DOWN + RIGHT, buff=0.08)
                        for (a, name), p in zip(tiles, points)])
        for i in range(3):
            anims = [FadeIn(points[i], scale=0.6), FadeIn(tags[i])]
            if i:
                anims.append(Create(line[i - 1]))
            self.play(*anims, run_time=0.7)
        self.say(f"More tokens, better captions. GR4 − GR = {interval('GR4 - GR')}.", wait=1.4)
        bg = self.point(axes, "BG", ORANGE, "diamond")
        bg_tag = text(f"BG  {cider('BG')[0]:.3f}", 20, INK, BOLD).next_to(bg[1], UP + LEFT, buff=0.1)
        self.play(FadeIn(bg, shift=DOWN * 0.6), FadeIn(bg_tag), run_time=0.9)
        self.say("BG, with about 7.4 tokens, lands between 4 and 16 tiles: the deficit tracks the token count.",
                 wait=2.0)
        group = VGroup(axes, decor, points, line, tags, bg, bg_tag)
        self.play(FadeOut(group), run_time=0.5)
        return group

    def hybrid(self, grid, boxes, axes_group):
        self.head("Hybrid arm OC", "Let the boxes choose which grid cells stay fine")
        self.play(FadeIn(grid), FadeIn(boxes), run_time=0.6)
        kept = [grid[r * 8 + c] for r in range(8) for c in range(8) if (r, c) in KEEP]
        self.say("Cells under a box, and under the box joining the top two, stay as they are.")
        self.play(LaggedStart(*[cell.animate.set_fill(AQUA, opacity=0.95) for cell in kept], lag_ratio=0.015),
                  run_time=1.2)
        means = VGroup()
        fades = []
        for cells in LEFT_OVER:
            if not cells:
                continue
            mobs = [grid[r * 8 + c] for r, c in cells]
            fades += [m.animate.set_fill(BLUE, opacity=0.18) for m in mobs]
            chip = Square(0.3, fill_color=BLUE, fill_opacity=1, stroke_color=INK, stroke_width=1.5).move_to(
                max(mobs, key=lambda m: float(((m.get_center() - grid.get_center()) ** 2).sum())).get_center())
            means.add(chip)
        self.say("The rest of each quarter becomes one mean token. Box features are not used.")
        self.play(*fades, run_time=0.8)
        self.play(LaggedStart(*[FadeIn(m, scale=1.6) for m in means], lag_ratio=0.2), run_time=0.8)
        count = VGroup(text("this image", 20, DIM),
                       text(f"1 whole view + {len(KEEP)} cells + {len(means)} means", 24, INK),
                       text(f"= {OC_TOKENS} tokens", 34, AQUA, BOLD),
                       text(f"OC averages {TOKENS['OC']:.0f} tokens; GR uses {TOKENS['GR']}.", 22, INK_2))
        count.arrange(DOWN, aligned_edge=LEFT, buff=0.18).move_to(RIGHT * 3.3 + DOWN * 0.2)
        self.play(LaggedStart(*[FadeIn(c, shift=LEFT * 0.1) for c in count], lag_ratio=0.35), run_time=1.3)
        self.wait(1.2)
        self.play(FadeOut(grid), FadeOut(boxes), FadeOut(means), FadeOut(count), run_time=0.5)

        # S9: the payoff on the ladder.
        self.head("Result", "OC against the full grid")
        self.play(FadeIn(axes_group), run_time=0.7)
        axes = axes_group[0]
        tile_tags, bg_point, bg_tag = axes_group[4], axes_group[5], axes_group[6]
        self.play(tile_tags[0].animate.set_opacity(0.3), tile_tags[1].animate.set_opacity(0.3),
                  bg_point.animate.set_opacity(0.3), bg_tag.animate.set_opacity(0.3), run_time=0.5)
        oc = self.point(axes, "OC", AQUA, "square")
        oc_tag = text(f"OC  {cider('OC')[0]:.3f}", 20, INK, BOLD).next_to(oc[1], UP + LEFT, buff=0.1)
        self.play(FadeIn(oc, shift=DOWN * 0.6), FadeIn(oc_tag), run_time=0.9)
        self.say(f"OC − GR = {interval('OC - GR')}: {cider('OC')[0]:.3f} with {TOKENS['OC']:.0f} tokens "
                 f"against {cider('GR')[0]:.3f} with {TOKENS['GR']}.", wait=1.2)
        gr = cider("GR")[0]
        _, (low, high) = contrast("OC - GR")
        x = math.log10(TOKENS["OC"]) + 0.09  # between OC and GR, clear of the OC label
        band = Line(axes.c2p(x, gr + low), axes.c2p(x, min(gr + high, 0.74)), stroke_color=AQUA, stroke_width=6)
        band_tag = text("GR + interval of OC − GR", 18, INK_2).next_to(band.get_top(), LEFT, buff=0.15)
        limit = DashedLine(axes.c2p(math.log10(4), gr - 0.04), axes.c2p(math.log10(80), gr - 0.04),
                           stroke_color=INK, stroke_width=2, dash_length=0.12)
        limit_tag = text("claim limit: GR − 0.04", 18, INK).next_to(limit, DOWN, buff=0.08).align_to(limit, RIGHT)
        self.play(Create(band), FadeIn(band_tag), run_time=0.8)
        self.play(Create(limit), FadeIn(limit_tag), run_time=0.8)
        self.say(f"The claim fixed before training needed the lower end above −0.04. It was {signed(low)}, "
                 f"so the claim does not hold.", wait=2.4, size=26)
        self.play(*[FadeOut(m) for m in (axes_group, oc, oc_tag, band, band_tag, limit, limit_tag)], run_time=0.5)

    def ending(self):
        if self.caption is not None:
            self.play(FadeOut(self.caption), run_time=0.3)
            self.caption = None
        self.head("Limits", "What these numbers do not show")
        lines = VGroup(text("Exploratory: every number uses 200 images the team has seen.", 28, INK),
                       text("The sealed 1,000-image test set has not been run.", 28, INK),
                       text("Three seeds per arm. 120 intervals with no correction.", 28, INK_2))
        lines.arrange(DOWN, aligned_edge=LEFT, buff=0.35).move_to(UP * 0.4)
        self.play(LaggedStart(*[FadeIn(m, shift=UP * 0.1) for m in lines], lag_ratio=0.4), run_time=1.6)
        repo = text("github.com/jhunter11/cse434-fp", 30, AQUA, font=MONO).move_to(DOWN * 1.6)
        self.play(FadeIn(repo), run_time=0.6)
        self.wait(2.5)
        self.play(*[FadeOut(m) for m in self.mobjects], run_time=0.8)
