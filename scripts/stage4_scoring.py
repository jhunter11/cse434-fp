"""Stage 4 scorer: the nine scores of ``docs/stage4-sealed.md`` for a list of items.

Each item holds ``image_path``, ``candidate`` (the text to score), and ``references``.
The function ``score_set`` returns one dict of nine scores per item, in order:

* sentence BLEU-4, METEOR, and CIDEr-D, as in ``role_swap_check.py``;
* CLIPScore, BERTScore F1, and RefCLIPScore, through ``fusion_check.score_items``;
* sentence-embedding cosine and NLI entailment, through ``captionbench.semantic``;
* the fused score F = z(CLIPScore) + z(BERTScore F1), with the fixed statistics of
  ``results/metric-panel/fusion.json``.

CIDEr-D is corpus-level: its document frequencies come from the references of all
items of one call. Call ``score_set`` once for each set that should share them.
Nothing here reads or writes a file except the fusion statistics.
"""

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fusion_check import score_items  # noqa: E402

from captionbench.evaluation import _load_bleu, _load_meteor, cider_d  # noqa: E402
from captionbench.semantic import semantic_scores  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SCORES = ("bleu4_sentence", "meteor", "cider_d", "clipscore", "bertscore_f1", "sbert_cosine", "nli_entailment",
          "refclipscore", "fusion")
FUSION_JSON = ROOT / "results" / "metric-panel" / "fusion.json"
FUSION_SHA256 = "418770e1952d079026a25940b1af29e0122831384a41a7738d503fb09d4c0b9e"
FROZEN_Z = {"clipscore": (0.7250729981913335, 0.09372185892266229),
            "bertscore_f1": (0.5496699942151705, 0.12931223329439265)}


def win(first, second):
    """1 when ``first`` is higher, one half on a tie, 0 otherwise."""
    return 1.0 if first > second else 0.5 if first == second else 0.0


def load_z_stats(path=FUSION_JSON):
    """The fixed z statistics ``{metric: (mean, sd)}`` from a fusion.json file.

    The default file must have the frozen SHA-256. Another path is accepted without that check.
    """
    path = Path(path)
    if path.resolve() == FUSION_JSON.resolve() and hashlib.sha256(path.read_bytes()).hexdigest() != FUSION_SHA256:
        raise ValueError("results/metric-panel/fusion.json differs from the frozen file")
    stats = json.loads(path.read_text(encoding="utf-8"))["z_stats"]
    return {m: (stats[m]["mean"], stats[m]["sd"]) for m in ("clipscore", "bertscore_f1")}


def fuse(clipscore, bertscore_f1, z_stats):
    """F, summed in the order of ``fusion_check.fuse`` (CLIPScore first)."""
    return sum((value - z_stats[m][0]) / z_stats[m][1]
               for m, value in (("clipscore", clipscore), ("bertscore_f1", bertscore_f1)))


def new_cache():
    """One cache for the CLIP and the semantic models. Share it between calls."""
    return {"clip": {}, "semantic": {}}


def provenance(cache):
    return {"semantic": cache["semantic"].get("provenance"), "clip_revision": cache["clip"].get("resolved")}


def score_set(items, cache=None, z_stats=None):
    """Nine scores for each item (``image_path``, ``candidate``, ``references``), in item order."""
    cache = cache if cache is not None else new_cache()
    z_stats = z_stats if z_stats is not None else load_z_stats()
    items = list(items)
    if not items:
        return []
    _, sentence_bleu, smoothing_class, tokenize = _load_bleu()
    meteor = _load_meteor()
    smoothing = smoothing_class(epsilon=0.1).method1
    refs = [[tokenize(r.lower()) for r in item["references"]] for item in items]
    hypotheses = [tokenize(item["candidate"].lower()) for item in items]
    cider = cider_d(refs, hypotheses)
    bleu = [float(sentence_bleu(ref, hyp, weights=(0.25,) * 4, smoothing_function=smoothing, auto_reweigh=False))
            for ref, hyp in zip(refs, hypotheses, strict=True)]
    meteors = [float(meteor(ref, hyp)) for ref, hyp in zip(refs, hypotheses, strict=True)]
    keyed = [{"key": n, "image_path": item["image_path"], "caption": item["candidate"],
              "references": item["references"]} for n, item in enumerate(items)]
    base = score_items(keyed, cache["clip"], cache["semantic"])
    semantic, _ = semantic_scores([item["candidate"] for item in items], [item["references"] for item in items],
                                  cache=cache["semantic"])
    out = []
    for n in range(len(items)):
        row = base[n]
        out.append({"bleu4_sentence": bleu[n], "meteor": meteors[n], "cider_d": cider[n],
                    "clipscore": row["clipscore"], "bertscore_f1": row["bertscore_f1"],
                    "sbert_cosine": semantic[n]["sbert_cosine"], "nli_entailment": semantic[n]["nli_entailment"],
                    "refclipscore": row["refclipscore"],
                    "fusion": fuse(row["clipscore"], row["bertscore_f1"], z_stats)})
    return out
