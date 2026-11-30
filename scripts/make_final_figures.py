"""Figures for the final paper, report, slides, and video.

Every number comes from the committed result files under ``results/``. The script
computes nothing new. It writes each figure as PNG (300 dpi) and PDF to
``--output`` (default ``docs/figures``).

The palette is the validated reference palette of the data-viz method: blue
#2a78d6, orange #eb6834, and aqua #1baf7a on the surface #fcfcfb. Aqua is under
3:1 contrast on that surface, so every aqua mark carries a visible label.

Every result uses the 200 confirmation images, so every figure is exploratory.

Example:
    python scripts/make_final_figures.py --output docs/figures
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SURFACE, INK, INK_2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
BLUE_RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
METRIC_NAMES = {"bleu4_sentence": "BLEU-4", "meteor": "METEOR", "cider_d": "CIDEr-D", "clipscore": "CLIPScore",
                "bertscore_f1": "BERTScore F1", "sbert_cosine": "Sentence embedding", "nli_entailment": "NLI entailment"}
# Visual tokens per image. Grid arms and tiles are fixed. BG: 1 whole-view token plus a mean of 6.39 detected
# boxes on the confirmation images. OC: 43.0 tokens on average (docs/region-study.md, "Hybrid arm OC").
TOKENS = {"GR4": 5, "GR16": 17, "GR": 65, "G": 64, "BG": 7.39, "OC": 43.0}


def style():
    plt.rcParams.update({
        "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10, "axes.edgecolor": MUTED,
        "axes.labelcolor": INK_2, "axes.titlecolor": INK, "axes.titlesize": 12, "axes.titleweight": "semibold",
        "axes.titlelocation": "left", "xtick.color": INK_2, "ytick.color": INK_2, "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": False, "legend.frameon": False})


def load(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def save(fig, out, name):
    for suffix in ("png", "pdf"):
        fig.savefig(out / f"{name}.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def hgrid(ax):
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def box(ax, x, y, w, h, text, face, edge, color=INK, size=9.5, weight="normal"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.02", facecolor=face,
                                edgecolor=edge, linewidth=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=color, weight=weight,
            linespacing=1.25)


def arrow(ax, start, end, color=MUTED):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=11, color=color, linewidth=1.2,
                                 shrinkA=2, shrinkB=2))


def pipeline(out):
    """F1: what the study does, from photo to scores."""
    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(0, 1)
    ax.axis("off")
    light_blue, light_orange, light_aqua, light_gray = "#e8f1fc", "#fdeee7", "#e4f6ef", "#f0efec"
    box(ax, 0.00, 0.40, 0.11, 0.20, "Flickr8k\nphoto", light_gray, MUTED, weight="semibold")
    box(ax, 0.15, 0.62, 0.17, 0.22, "DINOv2-base (frozen)\n16 x 16 patch\nfeatures", light_blue, BLUE)
    box(ax, 0.15, 0.16, 0.17, 0.22, "Faster R-CNN (COCO)\nup to 16 boxes\nscore >= 0.3", light_orange, ORANGE)
    box(ax, 0.37, 0.16, 0.15, 0.22, "RoIAlign\none feature\nper box", light_orange, ORANGE)
    box(ax, 0.37, 0.62, 0.15, 0.22, "Pooled to\n8 x 8 cells, tiles,\nor object cells", light_blue, BLUE)
    box(ax, 0.57, 0.36, 0.17, 0.28, "Caption decoder\nrelation block\n+ ORT geometry\n2 layers, width 256", light_aqua,
        AQUA, weight="semibold")
    box(ax, 0.79, 0.62, 0.21, 0.24, "Seven metrics\nBLEU, METEOR, CIDEr-D,\nCLIPScore, BERTScore,\nsentence embedding, NLI",
        light_gray, MUTED, size=8.8)
    box(ax, 0.79, 0.14, 0.21, 0.24, "Probes and checks\nN1 object swap\nN2 geometry shuffle\nN3 unsupported objects",
        light_gray, MUTED, size=8.8)
    arrow(ax, (0.11, 0.52), (0.15, 0.70))
    arrow(ax, (0.11, 0.48), (0.15, 0.30))
    arrow(ax, (0.32, 0.73), (0.37, 0.73))
    arrow(ax, (0.32, 0.27), (0.37, 0.27))
    # The patch features go to RoIAlign; the boxes choose the fine cells of the hybrid arm OC.
    arrow(ax, (0.30, 0.62), (0.40, 0.38))
    arrow(ax, (0.30, 0.38), (0.40, 0.62), color=ORANGE)
    arrow(ax, (0.52, 0.73), (0.57, 0.57))
    arrow(ax, (0.52, 0.27), (0.57, 0.43))
    arrow(ax, (0.74, 0.55), (0.79, 0.72))
    arrow(ax, (0.74, 0.45), (0.79, 0.28))
    ax.text(0.29, 0.555, "patch features", fontsize=8, color=INK_2, ha="right", va="center")
    ax.text(0.29, 0.445, "boxes choose\nthe cells (OC)", fontsize=8, color=INK_2, ha="right", va="center",
            style="italic")
    ax.text(0.0, 0.96, "How CaptionBench turns a photo into scores", fontsize=13, weight="semibold", color=INK)
    save(fig, out, "fig1-pipeline")


def design_tree(out):
    """F2: the study as an organization chart of arms, with the commit that fixed each design."""
    fig, ax = plt.subplots(figsize=(11.5, 5.6))
    ax.set_xlim(-0.02, 1.01)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.0, 0.97, "The eleven arms, in the order we designed them", fontsize=13, weight="semibold", color=INK)
    box(ax, 0.355, 0.78, 0.28, 0.12, "CaptionBench region study\none recipe, seeds 17, 29, 43", "#f0efec", MUTED,
        weight="semibold")
    group_width, leaf_width, leaf_height = 0.30, 0.115, 0.11
    groups = [
        (0.0, "Planned study arms\nfixed before any score", "#e8f1fc", BLUE,
         [("P", "plain grid\ndecoder"), ("C", "grid +\nrelation block"), ("G", "grid +\ngrid geometry"),
          ("BC", "boxes +\nrelation block"), ("BG", "boxes +\nORT geometry"), ("BGK", "BG + per-box\nclass loss")]),
        (0.345, "Control arms\nfixed before their training\n(commits 8112ca1, ce28c20)", "#fdeee7", ORANGE,
         [("GR", "64 cells in the\nregion model"), ("GB", "64 cells\n+ boxes"), ("GR4", "4 uniform\ntiles"),
          ("GR16", "16 uniform\ntiles")]),
        (0.69, "Hybrid arm\nfixed before its training\n(commit 6eb8bb0)", "#e4f6ef", AQUA,
         [("OC", "cells under the boxes\n+ 4 background means")]),
    ]
    for x, title, face, edge, leaves in groups:
        center = x + group_width / 2
        box(ax, x, 0.57, group_width, 0.13, title, face, edge, size=9, weight="semibold")
        arrow(ax, (0.495, 0.78), (center, 0.70))
        per_column = (len(leaves) + 1) // 2
        columns = [x + 0.015, x + group_width - leaf_width - 0.015] if len(leaves) > 1 else [center - 0.09]
        width = leaf_width if len(leaves) > 1 else 0.18
        for row, (name, text) in enumerate(leaves):
            column, line = divmod(row, per_column)
            lx, ly = columns[column], 0.39 - line * 0.155
            box(ax, lx, ly, width, leaf_height, f"{name}\n{text}", SURFACE, edge, size=8)
        for lx in columns:
            arrow(ax, (center, 0.556), (lx + width / 2, 0.39 + leaf_height + 0.012))
    save(fig, out, "fig2-study-design")


def blind_share(out):
    """F3: the share of each metric's score that a caption keeps on other images."""
    panel = load("results/metric-panel/metric-panel.json")["blind_share"]
    rows = sorted(((METRIC_NAMES[k], v["all decoders"]) for k, v in panel.items()), key=lambda item: item[1])
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    names, values = zip(*rows)
    ax.barh(names, values, color=BLUE, height=0.55)
    for y, value in enumerate(values):
        ax.text(value + 0.01, y, f"{value:.2f}", va="center", fontsize=9, color=INK)
    ax.set_xlim(0, 0.8)
    ax.set_xlabel("Score on donor images / score on the own image (18 decoder runs, 200 images)")
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_title("Blind share: how much score a caption keeps on the wrong image")
    ax.text(0, -0.30, "The blind share follows the zero point of each metric, so it compares systems on one metric. "
            "It does not rank metrics.", transform=ax.transAxes, fontsize=8.5, color=INK_2)
    save(fig, out, "fig3-blind-share")


def metric_panel(out):
    """F4: the seven metrics on three pairwise tests (0.5 = blind to the change)."""
    panel = load("results/metric-panel/metric-panel.json")["summary"]
    role = load("results/metric-panel/role-swap.json")["summary"]
    keys = list(METRIC_NAMES)
    tests = ["Own image\n(vs donor image)", "Object swap\n(before vs after)", "Role swap\n(man/dog swapped)"]
    values = [[panel["own_image_preference"]["all decoders"][k]["value"],
               panel["object_swap_preference"]["all decoders"][k]["value"],
               role[k]["prefers_original"]] for k in keys]
    fig, ax = plt.subplots(figsize=(7.4, 4.8))
    low, high = 0.5, 1.0
    for r, row in enumerate(values):
        best = [max(v[c] for v in values) for c in range(3)]
        for c, value in enumerate(row):
            step = min(len(BLUE_RAMP) - 1, int((value - low) / (high - low) * len(BLUE_RAMP)))
            face = BLUE_RAMP[step]
            ax.add_patch(Rectangle((c, r), 0.96, 0.92, facecolor=face, edgecolor=SURFACE, linewidth=2))
            text_color = SURFACE if step >= 4 else INK
            label = f"{value:.3f}" + ("  best" if abs(value - best[c]) < 1e-12 else "")
            ax.text(c + 0.48, r + 0.46, label, ha="center", va="center", fontsize=10, color=text_color,
                    weight="semibold" if "best" in label else "normal")
    ax.set_xlim(0, 3)
    ax.set_ylim(len(keys), 0)
    ax.set_xticks([c + 0.48 for c in range(3)], tests)
    ax.set_yticks([r + 0.46 for r in range(len(keys))], [METRIC_NAMES[k] for k in keys])
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.xaxis.tick_top()
    ax.set_title("Share of pairs where the metric prefers the grounded side (0.5 = blind)", pad=44)
    ax.text(0, -0.08, "Own image and object swap: 18 decoder runs, 200 images. Role swap: 199 reference pairs from "
            "94 images. No metric wins all three.", transform=ax.transAxes, fontsize=8.5, color=INK_2, va="top")
    save(fig, out, "fig4-metric-panel")


def ladder(out):
    """F5: caption score against the number of visual tokens."""
    table = load("results/region-study/region-study.json")["table"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, decode in zip(axes, ("greedy", "beam3")):
        def point(arm):
            entry = table[f"{arm}/{decode}"]["cider_d"]
            return entry["mean"], entry["sd"]
        tiles = ["GR4", "GR16", "GR"]
        ys = [point(a) for a in tiles]
        ax.errorbar([TOKENS[a] for a in tiles], [y for y, _ in ys], yerr=[s for _, s in ys], color=BLUE,
                    linewidth=2, marker="o", markersize=7, capsize=3, label="uniform tiles (GR4, GR16, GR)")
        for arm, (y, _) in zip(tiles, ys):
            ax.annotate(arm, (TOKENS[arm], y), textcoords="offset points", xytext=(8, -12), fontsize=9, color=INK)
        for arm, color, label in (("BG", ORANGE, "detected boxes (BG)"), ("OC", AQUA, "hybrid (OC)")):
            y, s = point(arm)
            ax.errorbar([TOKENS[arm]], [y], yerr=[s], color=color, marker="D" if arm == "BG" else "s",
                        markersize=8, capsize=3, linestyle="none", label=label)
            ax.annotate(arm, (TOKENS[arm], y), textcoords="offset points", xytext=(8, 6), fontsize=9, color=INK,
                        weight="semibold")
        g, _ = point("G")
        ax.axhline(g, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
        ax.text(4.6, g - 0.006, f"grid model G, 64 cells: {g:.3f}", fontsize=8.5, color=INK_2, va="top")
        ax.set_xscale("log")
        ax.set_xlim(4.2, 80)
        ax.set_xticks([5, 10, 20, 40, 65], ["5", "10", "20", "40", "65"])
        ax.set_xlabel("Visual tokens per image (log scale)")
        ax.set_title("Greedy decoding" if decode == "greedy" else "Three-beam decoding", fontsize=11)
        hgrid(ax)
    axes[0].set_ylim(0.57, 0.79)
    axes[0].set_ylabel("CIDEr-D (mean, error bar = seed SD)")
    axes[0].legend(loc="upper left", fontsize=8.5)
    fig.suptitle("More visual tokens give better captions. Under greedy decoding, the hybrid OC matches 64 cells",
                 x=0.06, ha="left", fontsize=12.5, weight="semibold", color=INK)
    fig.tight_layout()
    save(fig, out, "fig5-token-ladder")


def forest(out):
    """F6: the main contrasts (CIDEr-D, greedy) with 95% image-bootstrap intervals."""
    contrasts = load("results/region-study/region-study.json")["contrasts"]
    wanted = [("Planned", ["C - P", "G - C", "BC - C", "BG - BC", "BGK - BG", "BG - G"]),
              ("Controls", ["GR - G", "GB - GR", "GB - BG"]),
              ("Tile count", ["GR4 - GR", "GR16 - GR", "GR4 - BG"]),
              ("Hybrid", ["OC - GR", "OC - GR16", "OC - BG"])]
    lookup = {c["contrast"]: c for c in contrasts if c["decode"] == "greedy" and c["metric"] == "cider_d"}
    rows = [(group, name, lookup[name]) for group, names in wanted for name in names]
    fig, ax = plt.subplots(figsize=(7.6, 6.6))
    for y, (group, name, c) in enumerate(rows):
        low, high = c["ci95"]
        excludes = c["interval_excludes_zero"]
        ax.plot([low, high], [y, y], color=BLUE, linewidth=2)
        ax.plot([c["difference"]], [y], marker="o", markersize=7, color=BLUE,
                markerfacecolor=BLUE if excludes else SURFACE, markeredgewidth=1.6)
        ax.text(0.135, y, f"{c['difference']:+.3f} [{low:+.3f}, {high:+.3f}]", va="center", fontsize=8.5,
                color=INK)
    ax.axvline(0, color=MUTED, linewidth=1)
    ax.set_yticks(range(len(rows)), [name for _, name, _ in rows])
    ax.set_ylim(len(rows) - 0.5, -0.5)
    previous = None
    for y, (group, _, _) in enumerate(rows):
        if group != previous:
            ax.text(-0.197, y - 0.44, group, fontsize=8.5, weight="semibold", color=INK_2, va="top")
            if previous is not None:
                ax.axhline(y - 0.5, color=GRID, linewidth=0.8)
            previous = group
    ax.set_xlim(-0.2, 0.13)
    ax.set_xlabel("Difference in CIDEr-D, greedy decoding (95% image-bootstrap interval)")
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_title("Main contrasts. Filled dot: the interval excludes zero", pad=10)
    save(fig, out, "fig6-contrasts")


def swap_response(out):
    """F7: how often the caption adopts the swapped-in object word (probe N1, top box)."""
    arms = load("results/region-study/probes.json")["n1"]["variants"]["swap1"]["arms"]
    fig, ax = plt.subplots(figsize=(7.2, 4.0))

    def entry(arm):
        e = arms[arm]["adopted"]
        return e["seed_average"], e["ci95"]
    tiles = ["GR4", "GR16", "GR"]
    vals = [entry(a) for a in tiles]
    ax.plot([TOKENS[a] for a in tiles], [v for v, _ in vals], color=BLUE, linewidth=2, marker="o", markersize=7,
            label="uniform tiles")
    for arm, (v, (low, high)) in zip(tiles, vals):
        ax.plot([TOKENS[arm]] * 2, [low, high], color=BLUE, linewidth=1)
        ax.annotate(arm, (TOKENS[arm], v), textcoords="offset points", xytext=(8, -12), fontsize=9)
    for arm, color, marker in (("BG", ORANGE, "D"), ("OC", AQUA, "s")):
        v, (low, high) = entry(arm)
        ax.plot([TOKENS[arm]] * 2, [low, high], color=color, linewidth=1)
        ax.plot([TOKENS[arm]], [v], marker=marker, color=color, markersize=8, linestyle="none")
        ax.annotate(arm, (TOKENS[arm], v), textcoords="offset points", xytext=(8, 4), fontsize=9, weight="semibold")
    g, _ = entry("G")
    ax.axhline(g, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(4.6, g + 0.008, f"grid model G: {g:.2f}", fontsize=8.5, color=INK_2)
    ax.set_xscale("log")
    ax.set_xlim(4.2, 80)
    ax.set_xticks([5, 10, 20, 40, 65], ["5", "10", "20", "40", "65"])
    ax.set_ylim(0.3, 0.72)
    ax.set_xlabel("Visual tokens per image (log scale)")
    ax.set_ylabel("Share of captions that name the new object\n(seed average, 95% interval)")
    hgrid(ax)
    ax.set_title("Object swap (N1): the response grows with the token count")
    save(fig, out, "fig7-swap-response")


def smoothing(out):
    """F8: averaging background cells against averaging object cells, in trained runs."""
    check = load("results/region-study/object-cell-check.json")["arms"]
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    labels, x = [], 0
    for arm in ("G", "GR"):
        for edit, color in (("background", BLUE), ("objects", ORANGE)):
            e = check[arm][edit]["delta_cider_d"]
            ax.bar(x, e["mean"], color=color, width=0.7)
            ax.plot([x, x], e["ci95"], color=INK, linewidth=1.2)
            ax.text(x + 0.06, 0.004, f"{e['mean']:+.3f}".replace("-", "−"), ha="left", va="bottom",
                    fontsize=9, color=INK, weight="semibold")
            labels.append(f"{arm}\n{'background' if edit == 'background' else 'object'} cells\naveraged")
            x += 1
        x += 0.4
    ax.axhline(0, color=MUTED, linewidth=1)
    ax.set_xticks([0, 1, 2.4, 3.4], labels, fontsize=8.5)
    ax.set_ylim(-0.13, 0.04)
    ax.set_ylabel("Change in CIDEr-D (95% interval)")
    hgrid(ax)
    ax.set_title("Averaging background cells costs nothing measurable; averaging object cells does")
    save(fig, out, "fig8-detail-check")


def probes_sketch(out):
    """F9: what the probes and the hybrid arm do, drawn on an 8 x 8 grid."""
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.9))
    box_cells = {(r, c) for r in range(2, 7) for c in range(1, 5)}
    second = {(r, c) for r in range(3, 6) for c in range(5, 7)}

    def grid(ax, colors, title, note):
        for r in range(8):
            for c in range(8):
                ax.add_patch(Rectangle((c, r), 0.94, 0.94, facecolor=colors(r, c), edgecolor=SURFACE))
        ax.set_xlim(-0.2, 8.2)
        ax.set_ylim(8.2, -0.2)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(title, fontsize=11)
        ax.text(0, 9.4, note, fontsize=8.5, color=INK_2, va="top", wrap=True)

    grid(axes[0], lambda r, c: ORANGE if (r, c) in box_cells else "#dcdad4",
         "N1 object swap", "The cells under the top box get the\ncontent of another object (a donor).")
    axes[0].add_patch(Rectangle((0.9, 1.9), 4.1, 5.1, fill=False, edgecolor=INK, linewidth=2))
    quadrant = {0: "#cde2fb", 1: "#9ec5f4", 2: "#b7d3f6", 3: "#86b6ef"}
    # OC keeps the cells under each box and every cell of the box that joins the two top boxes.
    keep = {(r, c) for r in range(2, 7) for c in range(1, 7)}

    def hybrid(r, c):
        return AQUA if (r, c) in keep else quadrant[(r >= 4) * 2 + (c >= 4)]
    grid(axes[1], hybrid, "Hybrid OC tokens", "Object cells stay fine (aqua). The rest of each\nquarter becomes one mean token (blue).")
    grid(axes[2], lambda r, c: BLUE if (r, c) in box_cells else ("#9ec5f4" if (r, c) in second else "#dcdad4"),
         "N2 geometry shuffle", "The relation block sees each region at the\nposition of another; the features stay.")
    axes[2].add_patch(FancyArrowPatch((2.5, 4.5), (5.8, 4.2), connectionstyle="arc3,rad=-0.4", arrowstyle="<|-|>",
                                      mutation_scale=12, color=INK, linewidth=1.4))
    fig.suptitle("What the probes and the hybrid arm change (schematic, one 8 x 8 grid)", x=0.02, ha="left",
                 fontsize=12.5, weight="semibold", color=INK)
    save(fig, out, "fig9-probe-sketch")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--output", default=str(ROOT / "docs" / "figures"))
    args = parser.parse_args(argv)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    style()
    for make in (pipeline, design_tree, blind_share, metric_panel, ladder, forest, swap_response, smoothing,
                 probes_sketch):
        make(out)
        print(f"wrote {make.__name__}")


if __name__ == "__main__":
    main()
