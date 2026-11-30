"""Seven short silent clips for the slides. The presenter talks over them; the screen carries pictures and short labels.

Render all seven with Manim Community 0.22.1 from the repository root (no LaTeX needed):

    manim -r 1920,1080 --frame_rate 30 docs/video/clips.py -a

The clips show Flickr8k photos from data/flickr8k and decoder captions from outputs/region-study. Keep the renders
for class use and out of the public repository. Every number comes from results/ through the asserts in
captionbench_explainer.py (which this file imports) and the asserts below. Only adults and animals appear.

One idea per clip:
  Clip1Captioner      How the caption model reads a photo: 16 x 16 patches, 64 pieces, one word at a time.
  Clip2WrongPhoto     Move a caption to the wrong photo: CLIPScore keeps 61% of its score, CIDEr-D 8%,
                      yet CLIPScore still rates the right photo higher in 97% of pairs.
  Clip3TwoWays        Grid: 64 equal pieces. Boxes: the whole photo plus one piece per detected object.
  Clip4FewerPieces    Fewer pieces, lower score: 4, 16 and 64 tiles, and the box model lands among them (test set).
  Clip5Hybrid         The hybrid keeps the cells under the boxes and averages the rest: a third fewer pieces, same score
                      (test set).
  Clip6SwapOnePhoto   An eagle's features replace the dog's: the grid model's caption says bird, the box model's says dog.
  Clip7SwapAllPhotos  How often each model names the swapped-in object, over 200 photos.

The encoder sees a square view of each photo (Resize 256, CenterCrop 224), and the detector boxes are fractions of
that view. So every clip that draws boxes or cells draws them on that view, cut from the full-resolution photo.

Colours keep one meaning: ink for text and metrics, blue for grid cells and tiles, orange for detector boxes, aqua for
the hybrid. A pasted crop or a mosaic draws features as pixels; each clip that does so says so on screen.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
from manim import (BOLD, DOWN, LEFT, RIGHT, UL, UP, AnimationGroup, Arrow, Circumscribe, Create, Dot, FadeIn, FadeOut,
                   GrowFromEdge, Group, ImageMobject, LaggedStart, Line, Rectangle, ReplacementTransform, RoundedRectangle,
                   Scene, Square, Transform, VGroup)
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))
import captionbench_explainer as base  # noqa: E402,F401  (importing it runs the number checks)
from captionbench.coco_words import class_mentions  # noqa: E402
from captionbench_explainer import (ADOPTED, AQUA, BLIND, BLUE, BOXES, DETECTIONS, DIM, DONOR_IMAGE,  # noqa: E402
                                    HOOK_CAPTION, IMAGE, IMAGES, INK, INK_2, KEEP, LABELS, LEFT_OVER, MONO, OC_TOKENS,
                                    ORANGE, OWN, SCORES, SURFACE, TOKENS, WORK, at, box_tag, cell_box,
                                    frame_box, joining_box, mesh, picture, signed, span, text)

FOOT = "Exploratory: 200 confirmation photos the team has seen."
TEST_FOOT = "Sealed test: 1,000 photos that nobody looked at before the one run."
SEEDS = (17, 29, 43)
SWAP_IMAGE = "3235746553_a40416c00e.jpg"   # a brown dog running on a beach; one detector box, "dog"
EAGLE = "3242088278_43eea5d17e.jpg"        # its probe N1 donor: top box "bird", a bald eagle (swap_plan rebuilt 2026-11-30)
assert DETECTIONS[SWAP_IMAGE]["labels"] == ["dog"] and DETECTIONS[EAGLE]["labels"][0] == "bird"
SWAP_BOX, EAGLE_BOX = DETECTIONS[SWAP_IMAGE]["boxes"][0], DETECTIONS[EAGLE]["boxes"][0]
SWAP_ROWS, SWAP_COLS = span(SWAP_BOX[1], SWAP_BOX[3], 8), span(SWAP_BOX[0], SWAP_BOX[2], 8)
SWAP_CELLS = (SWAP_ROWS[1] - SWAP_ROWS[0]) * (SWAP_COLS[1] - SWAP_COLS[0])

# The sealed test run (docs/sealed-test.md): one run on the 1,000 test images, frozen in a75d915.
TEST = json.loads((base.ROOT / "results" / "sealed-test" / "region-study-test.json").read_text(encoding="utf-8"))
TEST_DETECTIONS = json.loads((base.ROOT / "outputs" / "sealed-test" / "cache" / "detections.json")
                             .read_text(encoding="utf-8"))
TEST_IDS = json.loads((base.ROOT / "configs" / "partition" / "test-ids.json").read_text(encoding="utf-8"))


def test_cider(arm):
    return TEST["table"][f"{arm}/greedy"]["cider_d"]["mean"]


def test_contrast(name):
    for row in TEST["contrasts"]:
        if row["contrast"] == name and row["decode"] == "greedy" and row["metric"] == "cider_d":
            return row["difference"], row["ci95"]
    raise KeyError(name)


def oc_tokens(boxes):
    keep = base.oc_mask(boxes)
    quarters = [[(r, c) for r in range(8) for c in range(8) if (r >= 4) == qr and (c >= 4) == qc]
                for qr in (False, True) for qc in (False, True)]
    return 1 + len(keep) + sum(1 for q in quarters if any(cell not in keep for cell in q))


TEST_TOKENS = {"GR4": 5, "GR16": 17, "GR": 65,
               "BG": sum(1 + len(TEST_DETECTIONS[i]["boxes"]) for i in TEST_IDS) / len(TEST_IDS),
               "OC": sum(oc_tokens(TEST_DETECTIONS[i]["boxes"]) for i in TEST_IDS) / len(TEST_IDS)}
assert len(TEST_IDS) == 1000 and f"{TEST_TOKENS['BG']:.1f}" == "7.1" and f"{TEST_TOKENS['OC']:.1f}" == "44.5"
assert [f"{test_cider(a):.3f}" for a in ("GR4", "GR16", "GR", "BG", "OC", "G")] == \
    ["0.549", "0.604", "0.641", "0.594", "0.634", "0.636"]
assert [signed(v) for v in (test_contrast("OC - GR")[0], *test_contrast("OC - GR")[1])] == ["−0.008", "−0.024", "+0.009"]


def run_caption(arm, seed, image_id, probe=None):
    """The caption one trained run wrote for one photo, before (probe None) or after a probe edit."""
    name = f"probes/region-{arm}-s{seed}-{probe}.jsonl" if probe else f"confirm-region-{arm}-s{seed}.jsonl"
    for line in (WORK / name).read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["image_id"] == image_id:
            return row["caption"]
    raise KeyError((arm, seed, image_id, probe))


def says(caption, word):
    return word in class_mentions(caption)


READ_CAPTION = run_caption("g", 29, SWAP_IMAGE)
GRID_BEFORE, GRID_AFTER = run_caption("g", 43, SWAP_IMAGE), run_caption("g", 43, SWAP_IMAGE, "swap1")
BOX_BEFORE, BOX_AFTER = run_caption("bg", 43, SWAP_IMAGE), run_caption("bg", 43, SWAP_IMAGE, "swap1")
SAYS_BIRD = {arm: sum(says(run_caption(arm, s, SWAP_IMAGE, "swap1"), "bird") for s in SEEDS) for arm in ("g", "bg")}
TOKENS_BG_TEXT = f"{TEST_TOKENS['BG']:.1f}"
assert says(READ_CAPTION, "dog") and says(GRID_BEFORE, "dog") and says(BOX_BEFORE, "dog")
assert says(GRID_AFTER, "bird") and not says(BOX_AFTER, "bird") and says(BOX_AFTER, "dog")
assert SAYS_BIRD == {"g": 3, "bg": 1} and SWAP_CELLS == 40
assert {LABELS[1], f"{OWN['clipscore']:.0%}"} == {"person", "97%"}


def view_array(image_id):
    """The square view the encoder sees (Resize 256, CenterCrop 224), cut from the full-resolution photo."""
    image = Image.open(IMAGES / image_id).convert("RGBA")
    w, h = image.size
    side = 224 / 256 * min(w, h)
    left, top = (w - side) / 2, (h - side) / 2
    return np.array(image.crop((round(left), round(top), round(left + side), round(top + side))))


def array_picture(array, height):
    mob = ImageMobject(np.asarray(array, dtype=np.uint8))
    mob.scale_to_fit_height(height)
    return mob


def view_picture(image_id, height, box=None):
    """The encoder's view of a photo, or one box of it (box in view fractions, as the detections are)."""
    array = view_array(image_id)
    if box is not None:
        h, w = array.shape[:2]
        array = array[round(box[1] * h):round(box[3] * h), round(box[0] * w):round(box[2] * w)]
    return array_picture(array, height)


def cell_slice(shape, r, c, n=8):
    h, w = shape[:2]
    return slice(round(r * h / n), round((r + 1) * h / n)), slice(round(c * w / n), round((c + 1) * w / n))


def mosaic(array, n):
    """The view averaged into n x n tiles: a pixel drawing of what n x n feature tiles keep."""
    out = array.copy()
    for r in range(n):
        for c in range(n):
            rows, cols = cell_slice(array.shape, r, c, n)
            out[rows, cols, :3] = array[rows, cols, :3].reshape(-1, 3).mean(axis=0)
    return out


def hybrid_view(array):
    """Kept cells stay; the other cells of each quarter take that quarter's mean colour."""
    out = array.copy()
    for cells in LEFT_OVER:
        if not cells:
            continue
        pixels = np.concatenate([array[cell_slice(array.shape, r, c)][..., :3].reshape(-1, 3) for r, c in cells])
        mean = pixels.mean(axis=0)
        for r, c in cells:
            rows, cols = cell_slice(array.shape, r, c)
            out[rows, cols, :3] = mean
    return out


def grid_lines(mob, n, color, width):
    group = VGroup()
    for k in range(1, n):
        group.add(Line(at(mob, k / n, 0), at(mob, k / n, 1), stroke_color=color, stroke_width=width))
        group.add(Line(at(mob, 0, k / n), at(mob, 1, k / n), stroke_color=color, stroke_width=width))
    return group


def hex_color(rgb):
    return "#%02x%02x%02x" % tuple(int(round(v)) for v in rgb)


def stretch_onto(mob, target):
    return mob.stretch_to_fit_width(target.width).stretch_to_fit_height(target.height).move_to(target)


class Clip:
    """Shared look for the clip scenes: a small label top-left, an optional footnote, and a closing hold."""

    def label(self, words):
        mob = text(words.upper(), 26, INK_2, BOLD).to_corner(UL, buff=0.45)
        self.play(FadeIn(mob), run_time=0.4)
        return mob

    def foot(self, words, size=22):
        mob = text(words, size, INK_2).to_edge(DOWN, buff=0.3)
        self.play(FadeIn(mob), run_time=0.5)
        return mob

    def close(self, hold=3.5):
        self.wait(hold)


class Clip1Captioner(Clip, Scene):
    def construct(self):
        self.label("How a caption model reads a photo")
        array = view_array(SWAP_IMAGE)
        photo = array_picture(array, 3.3).move_to([-4.85, 1.3, 0])
        self.play(FadeIn(photo), run_time=0.6)

        steps = VGroup()
        for number, line, sub in (
                ("1", "Cut the photo into 16 × 16 patches", "image encoder: DINOv2, trained by others and kept frozen"),
                ("2", "Average each 2 × 2 block: 64 pieces", "each piece is a list of 768 numbers, like a word token"),
                ("3", "Write the caption one word at a time", "each new word looks at all 64 pieces and the words so far")):
            head = text(f"{number}   {line}", 30, INK, BOLD)
            note = text(sub, 22, INK_2).next_to(head, DOWN, buff=0.1, aligned_edge=LEFT)
            steps.add(VGroup(head, note))
        steps.arrange(DOWN, aligned_edge=LEFT, buff=0.36)
        if steps.width > 9.0:
            steps.scale_to_fit_width(9.0)
        steps.next_to(photo, RIGHT, buff=0.55).align_to(photo, UP)

        fine = grid_lines(photo, 16, INK, 1.2).set_opacity(0.7)
        self.play(FadeIn(steps[0]), Create(fine), run_time=1.2)
        self.wait(1.4)
        coarse = mesh(photo, BLUE, 2.5)
        tiles = VGroup()
        for r in range(8):
            for c in range(8):
                rows, cols = cell_slice(array.shape, r, c)
                p1, p2 = at(photo, c / 8, r / 8), at(photo, (c + 1) / 8, (r + 1) / 8)
                tiles.add(Rectangle(width=p2[0] - p1[0], height=p1[1] - p2[1], stroke_width=0,
                                    fill_color=hex_color(array[rows, cols, :3].reshape(-1, 3).mean(axis=0)),
                                    fill_opacity=1).move_to((p1 + p2) / 2))
        self.play(FadeIn(steps[1]), FadeOut(fine), Create(coarse), run_time=1.0)
        self.play(FadeIn(tiles), run_time=0.8)
        self.wait(1.2)

        size, pitch = 0.3, 0.36
        x0, y0 = photo.get_left()[0] + size / 2, -1.05
        targets = [Square(size, stroke_width=0, fill_color=t.get_fill_color(), fill_opacity=1)
                   .move_to([x0 + (i % 16) * pitch, y0 - (i // 16) * pitch, 0]) for i, t in enumerate(tiles)]
        self.play(FadeOut(coarse), LaggedStart(*[Transform(t, g) for t, g in zip(tiles, targets)], lag_ratio=0.015),
                  run_time=1.8)
        strip_name = text("64 pieces in, like a sentence of 64 tokens (colours stand in for the numbers)", 20, INK_2)
        strip_name.next_to(tiles, UP, buff=0.12).align_to(tiles, LEFT)
        self.play(FadeIn(strip_name), run_time=0.4)
        self.wait(0.6)

        decoder = RoundedRectangle(corner_radius=0.15, width=4.3, height=1.25, stroke_color=INK_2, stroke_width=2,
                                   fill_color=SURFACE, fill_opacity=1)
        decoder.move_to([tiles.get_right()[0] + 2.65, tiles.get_center()[1], 0])
        inside = VGroup(text("caption decoder", 28, INK, BOLD), text("a small transformer we trained", 20, INK_2))
        inside.arrange(DOWN, buff=0.08).move_to(decoder)
        feed = Arrow(tiles.get_right() + RIGHT * 0.05, decoder.get_left(), buff=0.05, stroke_width=3, color=INK_2,
                     max_tip_length_to_length_ratio=0.3)
        self.play(FadeIn(decoder), FadeIn(inside), Create(feed), FadeIn(steps[2]), run_time=0.9)

        sentence = text(f"“{READ_CAPTION}”", 34, INK).move_to([decoder.get_center()[0], -3.05, 0])
        if sentence.get_left()[0] < photo.get_left()[0]:
            sentence.shift(RIGHT * (photo.get_left()[0] - sentence.get_left()[0]))
        assert len(sentence) == len(READ_CAPTION.replace(" ", "")) + 2
        out = Arrow(decoder.get_bottom(), [decoder.get_center()[0], sentence.get_top()[1] + 0.05, 0], buff=0.05,
                    stroke_width=3, color=INK_2, max_tip_length_to_length_ratio=0.3)
        self.play(Create(out), FadeIn(sentence[0]), run_time=0.4)
        index = 1
        for word in READ_CAPTION.split():
            part = sentence[index:index + len(word)]
            index += len(word)
            self.play(FadeIn(part, shift=UP * 0.08),
                      Circumscribe(tiles, color=INK_2, stroke_width=2, buff=0.06), run_time=0.5)
        self.play(FadeIn(sentence[index:]), run_time=0.2)
        self.foot("Training: guess the next word of the human captions, on 6,000 photos with 5 captions each.", 22)
        self.close()


class Clip2WrongPhoto(Clip, Scene):
    def construct(self):
        self.label("Does the score look at the photo?")
        own = picture(IMAGE, 4.0).move_to(LEFT * 3.3 + UP * 0.55)
        donor = picture(DONOR_IMAGE, 4.0).move_to(RIGHT * 3.6 + UP * 0.55)
        caption = text(f"“{HOOK_CAPTION}”", 32, INK).next_to(own, DOWN, buff=0.3)
        caption.shift(RIGHT * max(0.0, -6.6 - caption.get_left()[0]))
        self.play(FadeIn(own), FadeIn(caption, shift=UP * 0.1), run_time=0.8)
        self.wait(1.5)
        self.play(FadeIn(donor), run_time=0.7)
        target = caption.copy().next_to(donor, DOWN, buff=0.3)
        shift = max(0.0, target.get_right()[0] - 6.8)
        self.play(caption.animate(path_arc=-0.5).next_to(donor, DOWN, buff=0.3).shift(LEFT * shift), run_time=1.4)
        wrong = text("wrong photo", 26, INK_2, BOLD).next_to(donor, UP, buff=0.12)
        self.play(FadeIn(wrong), run_time=0.4)

        meters = VGroup()
        for i, (key, name) in enumerate((("clipscore", "CLIPScore keeps"), ("cider_d", "CIDEr-D keeps"))):
            y = -2.55 - i * 0.62
            track = RoundedRectangle(corner_radius=0.08, width=5.5, height=0.34, stroke_color=DIM, stroke_width=1.5,
                                     fill_opacity=0).move_to([0.4, y, 0])
            fill = Rectangle(width=max(0.001, 5.5 * BLIND[key]), height=0.34, stroke_width=0, fill_color=INK,
                             fill_opacity=0.9).align_to(track, LEFT).set_y(y)
            who = text(name, 28, INK_2).next_to(track, LEFT, buff=0.3)
            value = text(f"{BLIND[key]:.0%} of its score", 28, INK, BOLD).next_to(track, RIGHT, buff=0.3)
            meters.add(VGroup(track, fill, who, value))
        for track, fill, who, value in meters:
            self.play(FadeIn(track), FadeIn(who), GrowFromEdge(fill, LEFT), run_time=1.2)
            self.play(FadeIn(value), run_time=0.4)
            self.wait(0.8)
        self.wait(1.2)

        self.play(FadeOut(own), FadeOut(donor), FadeOut(caption), FadeOut(wrong), meters.animate.shift(UP * 3.9),
                  run_time=1.0)
        both = VGroup(text("Score one caption against both photos:", 28, INK_2),
                      text(f"CLIPScore rates its own photo higher in {OWN['clipscore']:.0%} of pairs.", 34, INK, BOLD))
        both.arrange(DOWN, aligned_edge=LEFT, buff=0.14).move_to([0, -0.85, 0])
        self.play(FadeIn(both, shift=UP * 0.1), run_time=0.7)
        self.wait(2.0)
        verdict = text(f"The {BLIND['clipscore']:.0%} is a high floor, not a blind grader.", 34, INK).move_to([0, -2.45, 0])
        self.play(FadeIn(verdict), run_time=0.6)
        self.foot(FOOT, 20)
        self.close(4.0)


class Clip3TwoWays(Clip, Scene):
    def construct(self):
        self.label("Two ways to give the photo to the decoder")
        photo = view_picture(IMAGE, 4.9).move_to([-3.4, 0.1, 0])
        self.play(FadeIn(photo), run_time=0.6)
        lines = mesh(photo)
        grid_side = VGroup(text("Grid model", 34, INK, BOLD), text(f"{TOKENS['G']} equal pieces", 44, BLUE, BOLD))
        grid_side.arrange(DOWN, aligned_edge=LEFT, buff=0.1)
        grid_side.next_to(photo, RIGHT, buff=0.6).align_to(photo, UP)
        self.play(Create(lines), run_time=1.2)
        self.play(FadeIn(grid_side, shift=LEFT * 0.1), run_time=0.5)
        self.wait(1.4)

        self.play(lines.animate.set_opacity(0.25), run_time=0.4)
        rects = VGroup(*[frame_box(photo, box) for box in BOXES])
        tags = VGroup(*[box_tag(photo, box, label, score) for box, label, score in zip(BOXES, LABELS, SCORES)])
        box_side = VGroup(text("Box model", 34, INK, BOLD), text("a detector finds the objects", 26, INK_2))
        box_side.arrange(DOWN, aligned_edge=LEFT, buff=0.1).next_to(grid_side, DOWN, buff=0.7, aligned_edge=LEFT)
        self.play(LaggedStart(*[AnimationGroup(Create(r), FadeIn(t)) for r, t in zip(rects, tags)], lag_ratio=0.35),
                  FadeIn(box_side, shift=LEFT * 0.1), run_time=1.8)
        self.wait(1.0)

        (r0, r1), (c0, c1) = span(BOXES[1][1], BOXES[1][3], 8), span(BOXES[1][0], BOXES[1][2], 8)
        man = VGroup(*[frame_box(photo, cell_box(r, c), BLUE, 1.5, fill=0.45)
                       for r in range(r0, r1) for c in range(c0, c1)])
        grid_note = text(f"Grid: the man covers {len(man)} pieces.", 28, INK)
        grid_note.next_to(photo, DOWN, buff=0.2).align_to(photo, LEFT)
        self.play(FadeIn(man), FadeIn(grid_note), run_time=0.7)
        self.wait(1.4)
        one = Square(0.42, stroke_width=0, fill_color=ORANGE, fill_opacity=0.95).move_to(rects[1])
        box_note = text("Box: he is 1 piece.", 28, INK).next_to(grid_note, RIGHT, buff=0.45)
        self.play(ReplacementTransform(man, one), FadeIn(box_note), run_time=1.3)
        self.wait(1.0)
        others = VGroup(*[Square(0.3, stroke_width=0, fill_color=ORANGE, fill_opacity=0.95).move_to(rects[i])
                          for i in range(len(BOXES)) if i != 1])
        count = VGroup(text(f"{1 + len(BOXES)} pieces here", 44, ORANGE, BOLD),
                       text(f"the whole photo + {len(BOXES)} boxes", 26, INK_2),
                       text(f"{TOKENS_BG_TEXT} on an average photo", 24, INK_2))
        count.arrange(DOWN, aligned_edge=LEFT, buff=0.1).next_to(box_side, DOWN, buff=0.3, aligned_edge=LEFT)
        self.play(FadeIn(others), FadeIn(count, shift=LEFT * 0.1), run_time=0.7)
        self.wait(1.0)
        self.foot("Each box squeezes everything inside it into one piece.", 28)
        self.close()


class Clip4FewerPieces(Clip, Scene):
    def construct(self):
        self.label("Fewer pieces, lower caption score")
        array = view_array(IMAGE)
        tiles = [("GR4", 2, "4 tiles"), ("GR16", 4, "16 tiles"), ("GR", 8, "64 cells")]
        xs = [-4.4, 0.0, 4.4]
        cards = []
        for (arm, n, name), x in zip(tiles, xs):
            pic = array_picture(mosaic(array, n), 2.2).move_to([x, 1.3, 0])
            title = text(f"{name} + whole photo", 26, INK, BOLD).next_to(pic, UP, buff=0.1)
            cards.append((pic, title))
        note = text("Same design as the box model; only the pieces differ. Tiles drawn as pixel averages.", 20, INK_2)
        note.next_to(Group(*[c[0] for c in cards]), DOWN, buff=0.12)

        lo, hi = math.log10(4), math.log10(80)
        y_lo, y_hi = 0.51, 0.66
        left_x, right_x, bottom_y, top_y = -5.6, 5.6, -3.0, -0.75

        def place(tokens, score):
            fx = (math.log10(tokens) - lo) / (hi - lo)
            fy = (score - y_lo) / (y_hi - y_lo)
            return np.array([left_x + fx * (right_x - left_x), bottom_y + fy * (top_y - bottom_y), 0.0])

        floor = Line([left_x, bottom_y, 0], [right_x, bottom_y, 0], stroke_color=DIM, stroke_width=2)
        axis_name = text("caption score (CIDEr-D) ↑      pieces per photo →", 20, INK_2)
        axis_name.move_to([0, -0.62, 0]).align_to(floor, LEFT)
        self.play(FadeIn(cards[0][0]), FadeIn(cards[0][1]), FadeIn(note), Create(floor), FadeIn(axis_name),
                  run_time=0.8)
        dots = []
        for i, ((arm, n, name), (pic, title)) in enumerate(zip(tiles, cards)):
            if i:
                self.play(FadeIn(pic), FadeIn(title), run_time=0.6)
            score = test_cider(arm)
            dot = Dot(place(TEST_TOKENS[arm], score), radius=0.11, color=BLUE)
            tag = VGroup(text(f"{score:.3f}", 26, INK, BOLD, font=MONO), text(f"{TEST_TOKENS[arm]} pieces", 20, INK_2))
            tag.arrange(RIGHT, buff=0.15, aligned_edge=DOWN)
            if arm == "GR":
                tag.next_to(dot, UP + LEFT, buff=0.08)
            else:
                tag.next_to(dot, DOWN + RIGHT, buff=0.06)
            anims = [FadeIn(dot, scale=0.5), FadeIn(tag)]
            if dots:
                anims.append(Create(Line(dots[-1].get_center(), dot.get_center(), stroke_color=BLUE, stroke_width=3)))
            self.play(*anims, run_time=0.7)
            dots.append(dot)
            self.wait(0.8)
        self.wait(1.0)
        bg = test_cider("BG")
        diamond = Square(0.24, fill_color=ORANGE, fill_opacity=1, stroke_width=0).rotate(math.pi / 4)
        diamond.move_to(place(TEST_TOKENS["BG"], bg))
        bg_tag = text(f"box model {bg:.3f}  ({TEST_TOKENS['BG']:.1f} pieces)", 24, INK, BOLD).next_to(diamond, UP, buff=0.12)
        self.play(FadeIn(diamond, shift=DOWN * 0.5), FadeIn(bg_tag), run_time=0.9)
        self.wait(1.6)
        verdict = VGroup(text("Fewer pieces → lower score.", 40, INK, BOLD),
                         text("The box model scores like tiles of a similar count.", 30, INK_2))
        verdict.arrange(DOWN, buff=0.2).move_to([0, 1.6, 0])
        self.play(*[FadeOut(m) for card in cards for m in card], FadeOut(note), run_time=0.6)
        self.play(FadeIn(verdict, shift=UP * 0.1), run_time=0.6)
        self.foot(TEST_FOOT, 20)
        self.close(4.0)


class Clip5Hybrid(Clip, Scene):
    def construct(self):
        self.label("Hybrid: sharp where the objects are")
        array = view_array(IMAGE)
        photo = array_picture(array, 4.9).move_to([-3.4, 0.1, 0])
        boxes = VGroup(*[frame_box(photo, b) for b in BOXES])
        self.play(FadeIn(photo), FadeIn(boxes), run_time=0.7)
        join = frame_box(photo, joining_box(BOXES[0], BOXES[1]), ORANGE, 3, dashed=True)
        join_note = text("plus one box around the man and his dog together", 24, INK_2)
        join_note.next_to(photo, DOWN, buff=0.2).align_to(photo, LEFT)
        self.play(Create(join), FadeIn(join_note), run_time=0.9)
        self.wait(1.4)

        mixed = array_picture(hybrid_view(array), 4.9).move_to(photo)
        kept = VGroup(*[frame_box(photo, cell_box(r, c), AQUA, 2) for r, c in sorted(KEEP)])
        quarters = VGroup(Line(at(photo, 0.5, 0), at(photo, 0.5, 1), stroke_color=AQUA, stroke_width=3),
                          Line(at(photo, 0, 0.5), at(photo, 1, 0.5), stroke_color=AQUA, stroke_width=3))
        self.play(FadeIn(mixed), FadeIn(kept), FadeIn(quarters), FadeOut(join_note), run_time=1.4)
        self.bring_to_front(boxes, join)
        mean_note = text("cells under a box stay; the rest of each quarter becomes one average", 24, INK_2)
        mean_note.next_to(photo, DOWN, buff=0.2).align_to(photo, LEFT)
        self.play(FadeIn(mean_note), run_time=0.5)
        means = sum(1 for q in LEFT_OVER if q)
        side = VGroup(text("this photo", 26, INK_2),
                      text(f"1 + {len(KEEP)} cells + {means} averages", 30, INK),
                      text(f"{OC_TOKENS} pieces", 52, AQUA, BOLD)).arrange(DOWN, aligned_edge=LEFT, buff=0.12)
        side.next_to(photo, RIGHT, buff=0.6).align_to(photo, UP)
        self.play(FadeIn(side, shift=LEFT * 0.1), run_time=0.6)
        self.wait(1.8)

        oc, gr = test_cider("OC"), test_cider("GR")
        diff, (low, high) = test_contrast("OC - GR")
        result = VGroup(text("caption score (CIDEr-D)", 24, INK_2),
                        text(f"hybrid     {oc:.3f}   {TEST_TOKENS['OC']:.1f} pieces on average", 26, AQUA, BOLD),
                        text(f"64 cells   {gr:.3f}   {TEST_TOKENS['GR']} pieces", 26, BLUE, BOLD),
                        text(f"difference {signed(diff)}, 95% interval [{signed(low)}, {signed(high)}]", 22, INK_2))
        result.arrange(DOWN, aligned_edge=LEFT, buff=0.14).next_to(side, DOWN, buff=0.55, aligned_edge=LEFT)
        if result.get_right()[0] > 6.9:
            result.shift(LEFT * (result.get_right()[0] - 6.9))
        self.play(LaggedStart(*[FadeIn(m, shift=LEFT * 0.1) for m in result], lag_ratio=0.3), run_time=1.2)
        self.wait(1.4)
        verdict = text("A third fewer pieces, the same score.", 30, INK, BOLD)
        verdict.next_to(result, DOWN, buff=0.35, aligned_edge=LEFT)
        self.play(FadeIn(verdict), run_time=0.5)
        self.foot(TEST_FOOT, 20)
        self.close(4.0)


class Clip6SwapOnePhoto(Clip, Scene):
    def construct(self):
        self.label("Swap test: an eagle where the dog was")
        photo = view_picture(SWAP_IMAGE, 3.4).move_to([-4.85, 1.2, 0])
        self.play(FadeIn(photo), run_time=0.6)
        dog_box = frame_box(photo, SWAP_BOX)
        dog_tag = box_tag(photo, SWAP_BOX, "dog", DETECTIONS[SWAP_IMAGE]["scores"][0])
        self.play(Create(dog_box), FadeIn(dog_tag), run_time=0.7)
        self.wait(0.8)
        donor = view_picture(EAGLE, 2.3).move_to([4.95, 1.75, 0])
        eagle_frame = frame_box(donor, EAGLE_BOX)
        eagle_tag = box_tag(donor, EAGLE_BOX, "bird", DETECTIONS[EAGLE]["scores"][0])
        donor_name = text("another photo", 22, INK_2).next_to(donor, DOWN, buff=0.12)
        self.play(FadeIn(donor), FadeIn(donor_name), run_time=0.6)
        self.play(Create(eagle_frame), FadeIn(eagle_tag), run_time=0.6)
        self.wait(0.6)

        def note(name, color, *lines):
            group = VGroup(text(name, 28, color, BOLD), *[text(line, 24, INK) for line in lines],
                           text("(drawn as pixels; the model gets features)", 20, INK_2))
            group.arrange(DOWN, aligned_edge=LEFT, buff=0.08)
            return group.next_to(photo, RIGHT, buff=0.45).align_to(photo, UP).shift(DOWN * 0.15)

        def rows(name, color, before, after, y):
            group = VGroup()
            for i, (key, words, weight) in enumerate(((f"{name}, before", before, None), ("after", after, BOLD))):
                key_mob = text(key, 24, color, BOLD)
                line = text(f"“{words}”", 28, INK, weight)
                key_mob.move_to([-2.0, y - i * 0.5, 0], aligned_edge=RIGHT)
                line.next_to(key_mob, RIGHT, buff=0.3)
                group.add(VGroup(key_mob, line))
            return group

        (r0, r1), (c0, c1) = SWAP_ROWS, SWAP_COLS
        cells = mesh(photo, BLUE, 1.5).set_opacity(0.6)
        block = frame_box(photo, (c0 / 8, r0 / 8, c1 / 8, r1 / 8), BLUE, 5)
        self.play(Create(cells), Create(block), FadeOut(dog_tag), FadeOut(dog_box), run_time=0.9)
        crop = stretch_onto(view_picture(EAGLE, 1, EAGLE_BOX), eagle_frame)
        self.add(crop)
        self.play(stretch_onto(crop.animate, block), run_time=1.6)
        self.bring_to_front(cells, block)
        grid_note = note("Grid model", BLUE, f"{SWAP_CELLS} of its 64 pieces", "now hold the eagle")
        self.play(FadeIn(grid_note), run_time=0.5)
        self.wait(1.0)
        grid_rows = rows("Grid model", BLUE, GRID_BEFORE, GRID_AFTER, -0.95)
        self.play(FadeIn(grid_rows[0], shift=UP * 0.1), run_time=0.5)
        self.wait(1.6)
        self.play(FadeIn(grid_rows[1], shift=UP * 0.1), run_time=0.5)
        self.wait(2.2)

        self.play(FadeOut(cells), FadeOut(block), FadeOut(crop), FadeOut(grid_note), run_time=0.6)
        self.play(Create(dog_box), run_time=0.5)
        crop = stretch_onto(view_picture(EAGLE, 1, EAGLE_BOX), eagle_frame)
        self.add(crop)
        self.play(stretch_onto(crop.animate, dog_box), run_time=1.4)
        self.bring_to_front(dog_box)
        pieces = 1 + len(DETECTIONS[SWAP_IMAGE]["boxes"])
        box_note = note("Box model", ORANGE, f"its dog box (1 of {pieces} pieces)", "now holds the eagle")
        self.play(FadeIn(box_note), run_time=0.5)
        self.wait(1.0)
        box_rows = rows("Box model", ORANGE, BOX_BEFORE, BOX_AFTER, -2.15)
        self.play(FadeIn(box_rows[0], shift=UP * 0.1), run_time=0.5)
        self.wait(1.6)
        self.play(FadeIn(box_rows[1], shift=UP * 0.1), run_time=0.5)
        self.wait(1.8)
        tally = text(f"Over 3 training runs each, the grid model said “bird” {SAYS_BIRD['g']} of 3 times; "
                     f"the box model, {SAYS_BIRD['bg']} of 3.", 24, INK).move_to([0, -3.2, 0])
        self.play(FadeIn(tally), run_time=0.5)
        self.close(4.0)


class Clip7SwapAllPhotos(Clip, Scene):
    def construct(self):
        top = self.label("Swap test across 200 photos")
        question = text("How often does the new caption name the swapped-in object?", 30, INK)
        question.next_to(top, DOWN, buff=0.3, aligned_edge=LEFT)
        self.play(FadeIn(question), run_time=0.5)
        groups = [("Grid models", ("P", "C", "G"), BLUE, "3 designs, 3 training runs each"),
                  ("64 cells, box design", ("GR",), BLUE, "the box model's design, given 64 cells"),
                  ("Box models", ("BC", "BG", "BGK"), ORANGE, "3 designs, 3 training runs each"),
                  ("4 tiles, box design", ("GR4",), BLUE, "the box model's design, given 4 tiles")]
        y = 1.75
        rows = []
        for name, arms, color, about in groups:
            values = [ADOPTED[a] for a in arms]
            low, high = min(values), max(values)
            title = text(name, 30, INK, BOLD).move_to([-2.4, y + 0.12, 0], aligned_edge=RIGHT)
            sub = text(about, 18, INK_2).next_to(title, DOWN, buff=0.06).align_to(title, RIGHT)
            bar = Rectangle(width=8 * high, height=0.5, stroke_width=0, fill_color=color, fill_opacity=0.9)
            bar.move_to([-2.1, y, 0], aligned_edge=LEFT)
            value = text(f"{low:.0%}" if len(arms) == 1 else f"{low:.0%} to {high:.0%}", 30, INK, BOLD)
            value.next_to(bar, RIGHT, buff=0.2)
            rows.append(VGroup(title, sub, bar, value))
            y -= 1.15
        for title, sub, bar, value in rows:
            self.play(FadeIn(title), FadeIn(sub), GrowFromEdge(bar, LEFT), run_time=0.9)
            self.play(FadeIn(value), run_time=0.4)
            self.wait(1.0)
        verdict = text("Few pieces, boxes or tiles: the caption follows the swap less often.", 30, INK, BOLD)
        verdict.move_to([0, -2.75, 0])
        self.play(FadeIn(verdict), run_time=0.6)
        notes = VGroup(text("Caveat: the swap changes more pieces in grid models than in box models.", 20, INK_2),
                       text(FOOT, 20, INK_2)).arrange(DOWN, buff=0.08).to_edge(DOWN, buff=0.25)
        self.play(FadeIn(notes), run_time=0.5)
        self.close(4.0)
