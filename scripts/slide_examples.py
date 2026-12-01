"""Scores for the worked examples in the final presentation.

The deck shows a few real captions next to their scores. This script computes
those scores, so that every number on a slide traces to a file. It reads the
captions from the local study files by image ID and run name, and writes the
scores only, with no caption text, to ``results/presentation/slide-examples.json``.
The caption text goes to ``outputs/presentation/slide-examples-text.json`` (outside git).

Scores: the nine scores of ``scripts/stage4_scoring.py``. CIDEr-D depends on the
image set that fixes its document frequencies. Here that set is the 200
confirmation images for the decoder examples. One role-swap pair is too small an
image set, so the role-swap example has no CIDEr-D value.
Every example uses confirmation or validation images, so every number is exploratory.

Example:
    python scripts/slide_examples.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from role_swap_check import role_swap  # noqa: E402
from stage4_scoring import SCORES, new_cache, score_set  # noqa: E402

from captionbench.data import load_manifest, read_jsonl  # noqa: E402
from captionbench.evaluation import _load_bleu, cider_d  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "outputs" / "region-study"

# (name, image, run, caption file kind, scored image). Kinds: "confirm" (unedited), "swap1" (N1), "relation" (N2).
DECODER_TEXTS = [
    ("photo", "2344699642_4fae2f4e07.jpg", "region-g-s17", "confirm", "2344699642_4fae2f4e07.jpg"),
    ("wrong_image", "2344699642_4fae2f4e07.jpg", "region-g-s17", "confirm", "640053014_549d2f23d2.jpg"),
    ("wrong_object_before", "2217328285_b1d55c17ca.jpg", "region-bgk-s43", "confirm", "2217328285_b1d55c17ca.jpg"),
    ("wrong_object_after", "2217328285_b1d55c17ca.jpg", "region-bgk-s43", "swap1", "2217328285_b1d55c17ca.jpg"),
    ("n2_kayak_before", "2631625732_75b714e685.jpg", "region-bgk-s17", "confirm", "2631625732_75b714e685.jpg"),
    ("n2_kayak_after", "2631625732_75b714e685.jpg", "region-bgk-s17", "relation", "2631625732_75b714e685.jpg"),
    ("n2_table_before", "3712574653_e009f76d19.jpg", "region-bg-s43", "confirm", "3712574653_e009f76d19.jpg"),
    ("n2_table_after", "3712574653_e009f76d19.jpg", "region-bg-s43", "relation", "3712574653_e009f76d19.jpg"),
    ("n2_street_before", "27782020_4dab210360.jpg", "region-bgk-s43", "confirm", "27782020_4dab210360.jpg"),
    ("n2_street_after", "27782020_4dab210360.jpg", "region-bgk-s43", "relation", "27782020_4dab210360.jpg"),
]
ROLE_SWAP = ("role_swap", "2598012140_832863fcb9.jpg", 4)  # image and reference index


def caption(image_id, run, kind):
    path = WORK / f"confirm-{run}.jsonl" if kind == "confirm" else WORK / "probes" / f"{run}-{kind}.jsonl"
    return next(row["caption"] for row in read_jsonl(path) if row["image_id"] == image_id)


def n2_summary(manifest, confirm, cache, tokenize):
    """Mean change of CLIPScore, BERTScore F1 and CIDEr-D over every N2 caption that changed (BG and BGK runs)."""
    befores, afters, images = [], [], []
    for arm in ("bg", "bgk"):
        for seed in (17, 29, 43):
            run = f"region-{arm}-s{seed}"
            base = {row["image_id"]: row["caption"] for row in read_jsonl(WORK / f"confirm-{run}.jsonl")}
            for row in read_jsonl(WORK / "probes" / f"{run}-relation.jsonl"):
                if row["caption"] != base[row["image_id"]]:
                    befores.append(base[row["image_id"]])
                    afters.append(row["caption"])
                    images.append(row["image_id"])
    keys = ("clipscore", "bertscore_f1", "cider_d")
    scored = {}
    for kind, texts in (("before", befores), ("after", afters)):
        rows = score_set([{"image_path": manifest[i]["image_path"], "candidate": t,
                           "references": manifest[i]["references"]} for i, t in zip(images, texts, strict=True)],
                         cache)
        refs = [[tokenize(r.lower()) for r in manifest[i]["references"]] for i in confirm]
        for row, i, t in zip(rows, images, texts, strict=True):
            hypotheses = [[] for _ in confirm]
            hypotheses[confirm.index(i)] = tokenize(t.lower())
            row["cider_d"] = cider_d(refs, hypotheses)[confirm.index(i)]
        scored[kind] = rows
    out = {"changed_captions": len(images), "images": len(set(images)), "runs": "BG and BGK, seeds 17, 29, 43"}
    for k in keys:
        d = [a[k] - b[k] for a, b in zip(scored["after"], scored["before"], strict=True)]
        out[k] = {"mean_change": sum(d) / len(d), "mean_absolute_change": sum(abs(x) for x in d) / len(d),
                  "mean_before": sum(b[k] for b in scored["before"]) / len(d),
                  "prefers_real_positions": sum(1.0 if x < 0 else 0.5 if x == 0 else 0.0 for x in d) / len(d)}
    return out


def main():
    manifest = {row["image_id"]: row for row in load_manifest(ROOT / "data" / "flickr8k.jsonl")}
    confirm = sorted(json.loads((ROOT / "configs" / "partition" / "confirm-ids.json").read_text(encoding="utf-8")))
    _, _, _, tokenize = _load_bleu()
    cache, scores, texts = new_cache(), {}, {}

    # Decoder captions: nine scores on the scored image; CIDEr-D with the confirmation images as the image set.
    items = []
    for name, image, run, kind, scored in DECODER_TEXTS:
        text = caption(image, run, kind)
        texts[name] = text
        items.append({"image_path": manifest[scored]["image_path"], "candidate": text,
                      "references": manifest[scored]["references"]})
    for (name, *_), values in zip(DECODER_TEXTS, score_set(items, cache), strict=True):
        scores[name] = values
    refs = [[tokenize(r.lower()) for r in manifest[i]["references"]] for i in confirm]
    for name, _, _, _, scored in DECODER_TEXTS:
        hypotheses = [[] for _ in confirm]
        hypotheses[confirm.index(scored)] = tokenize(texts[name].lower())
        scores[name]["cider_d"] = cider_d(refs, hypotheses)[confirm.index(scored)]

    # Role swap: CLIPScore on the image; the reference metrics against the other four references.
    name, image, index = ROLE_SWAP
    row = manifest[image]
    original, swapped = role_swap(row["references"][index])
    others = [r for j, r in enumerate(row["references"]) if j != index]
    texts[f"{name}_original"], texts[f"{name}_swapped"] = original, swapped
    pair = score_set([{"image_path": row["image_path"], "candidate": text, "references": others}
                      for text in (original, swapped)], cache)
    scores[f"{name}_original"], scores[f"{name}_swapped"] = pair
    for key in (f"{name}_original", f"{name}_swapped"):
        scores[key]["cider_d"] = None

    n2 = n2_summary(manifest, confirm, cache, tokenize)
    output = {"schema": "captionbench-slide-examples/v1", "status": "exploratory (confirmation and validation images)",
              "scores": list(SCORES), "decoder_examples": [
                  {"name": n, "image_id": i, "run": r, "caption_kind": k, "scored_image": s} for n, i, r, k, s in
                  DECODER_TEXTS],
              "role_swap_example": {"image_id": image, "reference_index": index},
              "cider_d_image_set": "200 confirmation images (decoder examples); none for the role swap",
              "values": scores, "n2_changed_summary": n2}
    out = ROOT / "results" / "presentation"
    out.mkdir(parents=True, exist_ok=True)
    (out / "slide-examples.json").write_text(json.dumps(output, indent=1) + "\n", encoding="utf-8")
    local = ROOT / "outputs" / "presentation"
    local.mkdir(parents=True, exist_ok=True)
    (local / "slide-examples-text.json").write_text(json.dumps(texts, indent=1) + "\n", encoding="utf-8")
    print("n2 summary", json.dumps(n2, indent=1))
    for key, values in scores.items():
        print(key, {k: None if v is None else round(v, 3) for k, v in values.items()})


if __name__ == "__main__":
    main()
