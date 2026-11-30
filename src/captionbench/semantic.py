"""Reference-based semantic metrics: BERTScore F1, sentence-embedding cosine, and NLI entailment.

Three families, each compared with the five references of an image:

* ``bertscore_f1``: BERTScore (Zhang et al., ICLR 2020) with roberta-large, layer
  17, no idf, baseline rescaling, and the package's multi-reference rule (the best
  reference). Each text is encoded alone, then tokens are matched greedily.
* ``sbert_cosine``: cosine similarity of all-MiniLM-L6-v2 sentence embeddings,
  best reference. Each text is encoded alone into one vector.
* ``nli_entailment``: probability that a reference entails the caption, from an
  NLI cross-encoder (DeBERTa-v3-base trained on SNLI and MultiNLI), best
  reference. The model reads the reference and the caption together, with
  attention across both.

``cache`` is an optional dict shared across calls. It keeps the loaded models and
the computed scores, so repeated (caption, references) pairs are not scored again.
"""

import hashlib
import json

BERTSCORE_MODEL = "roberta-large"
BERTSCORE_LAYERS = 17
SBERT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
NLI_MODEL = "cross-encoder/nli-deberta-v3-base"
SEMANTIC_METRICS = ("bertscore_f1", "sbert_cosine", "nli_entailment")


def _key(caption, references):
    return hashlib.sha256(json.dumps([caption, list(references)], ensure_ascii=False).encode("utf-8")).hexdigest()


def _load(cache, device):
    if "bertscore" in cache:
        if cache["device"] != device:
            raise ValueError("A semantic cache must keep one device.")
        return
    from bert_score import BERTScorer
    from sentence_transformers import CrossEncoder, SentenceTransformer

    bertscore = BERTScorer(model_type=BERTSCORE_MODEL, num_layers=BERTSCORE_LAYERS, lang="en",
                           rescale_with_baseline=True, idf=False, device=device, batch_size=64)
    nli = CrossEncoder(NLI_MODEL, device=device)
    labels = {name.lower(): index for index, name in nli.model.config.id2label.items()}
    if "entailment" not in labels:
        raise ValueError(f"{NLI_MODEL} has no entailment label: {labels}")
    cache.update(device=device, bertscore=bertscore, nli=nli, entailment_index=labels["entailment"],
                 sbert=SentenceTransformer(SBERT_MODEL, device=device), vectors={}, scores={},
                 provenance={
                     "bertscore": {"model": BERTSCORE_MODEL, "layer": BERTSCORE_LAYERS, "idf": False,
                                   "rescale_with_baseline": True, "references": "best of 5 (package rule)",
                                   "hash": bertscore.hash,
                                   "model_commit": getattr(bertscore._model.config, "_commit_hash", None)},
                     "sbert": {"model": SBERT_MODEL, "references": "best cosine of 5"},
                     "nli": {"model": NLI_MODEL, "premise": "reference", "hypothesis": "caption",
                             "score": "best P(entailment) of 5", "labels": nli.model.config.id2label,
                             "model_commit": getattr(nli.model.config, "_commit_hash", None)}})


def semantic_scores(captions, references, device="auto", cache=None, batch_size=64):
    """Score parallel lists: ``captions[k]`` against the list ``references[k]``.

    Returns one dict per caption with the three metrics, and a provenance record.
    """
    import torch

    if len(captions) != len(references):
        raise ValueError("captions and references must have the same length.")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    cache = {} if cache is None else cache
    _load(cache, device)
    keys = [_key(caption, refs) for caption, refs in zip(captions, references, strict=True)]
    first = {}
    for index, key in enumerate(keys):
        if key not in cache["scores"] and key not in first:
            first[key] = index
    unique = list(first.values())
    if unique:
        cands = [captions[i] for i in unique]
        refs = [list(references[i]) for i in unique]
        _, _, f1 = cache["bertscore"].score(cands, refs, batch_size=batch_size)
        texts = [text for text in dict.fromkeys([*cands, *(r for group in refs for r in group)])
                 if text not in cache["vectors"]]
        if texts:
            vectors = cache["sbert"].encode(texts, batch_size=batch_size, convert_to_tensor=True,
                                            normalize_embeddings=True, show_progress_bar=False)
            cache["vectors"].update(zip(texts, vectors, strict=True))
        pairs = [(reference, caption) for caption, group in zip(cands, refs, strict=True) for reference in group]
        logits = torch.as_tensor(cache["nli"].predict(pairs, batch_size=batch_size, show_progress_bar=False))
        entail = logits.float().softmax(dim=-1)[:, cache["entailment_index"]].tolist()
        offset = 0
        for position, index in enumerate(unique):
            caption, group = cands[position], refs[position]
            cosine = max(float((cache["vectors"][caption] * cache["vectors"][r]).sum()) for r in group)
            cache["scores"][keys[index]] = {"bertscore_f1": float(f1[position]), "sbert_cosine": cosine,
                                            "nli_entailment": max(entail[offset:offset + len(group)])}
            offset += len(group)
    return [dict(cache["scores"][key]) for key in keys], cache["provenance"]


__all__ = ["SEMANTIC_METRICS", "semantic_scores", "BERTSCORE_MODEL", "SBERT_MODEL", "NLI_MODEL"]
