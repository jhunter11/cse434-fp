"""Role-swap check: does each caption metric prefer a sentence over the same sentence with its roles swapped?

For each human reference of the validation images, a rule swaps the two
people or animals that the sentence names ("a man chases a dog" becomes "a dog
chases a man"). The rule only swaps when:

* the sentence names exactly two such entities, with two different singular words;
* the words between them hold a verb-like word (ending in "s" or "ing") and no
  "and", "or", or "with", so that the swap changes who does what.

Each metric scores the original and the swapped sentence on the same image:
reference-based metrics against the other four references of that image, and
CLIPScore against the image itself. The value is the share of pairs in which the
original scores higher. Ties count one half. 0.5 means the metric ignores the swap.

This is the swap-style test of ARO (Yuksekgonul et al., ICLR 2023) and similar
benchmarks, applied to these metrics on Flickr8k references. It uses validation
images only. The test images stay sealed.

Example:
    python scripts/role_swap_check.py --manifest data/flickr8k.jsonl --output-dir results/metric-panel
"""

import argparse
import json
import random
import re
import statistics
import time
from pathlib import Path

from captionbench.data import load_manifest
from captionbench.evaluation import _load_bleu, _load_meteor, cider_d

ENTITIES = {"man", "woman", "boy", "girl", "child", "kid", "baby", "toddler", "person", "guy", "lady",
            "player", "dog", "puppy", "cat", "horse", "cow", "bird", "bull", "sheep"}
BLOCKERS = {"and", "or", "with", ","}
WORD = re.compile(r"[A-Za-z]+|[^A-Za-z\s]")
METRICS = ("bleu4_sentence", "meteor", "cider_d", "clipscore", "bertscore_f1", "sbert_cosine", "nli_entailment")


def join(tokens):
    return re.sub(r"\s+([.,!?;:])", r"\1", " ".join(tokens))


def role_swap(sentence):
    """Return (original, swapped) rebuilt from the same tokens, or None when the rule does not apply.

    Both sentences go through the same token join, so spacing cannot differ between them.
    """
    tokens = WORD.findall(sentence)
    positions = [index for index, token in enumerate(tokens) if token.lower() in ENTITIES]
    if len(positions) != 2:
        return None
    first, second = positions
    if tokens[first].lower() == tokens[second].lower():
        return None
    between = [token.lower() for token in tokens[first + 1:second]]
    if any(token in BLOCKERS for token in between):
        return None
    if not any(len(token) > 3 and (token.endswith("ing") or token.endswith("s")) for token in between):
        return None

    def recase(word, like):
        return word.capitalize() if like[:1].isupper() else word.lower()

    swapped = list(tokens)
    swapped[first] = recase(tokens[second], tokens[first])
    swapped[second] = recase(tokens[first], tokens[second])
    return join(tokens), join(swapped)


def cluster_bootstrap(values, clusters, samples, seed):
    """Resample images (clusters) with replacement, keeping every pair of a drawn image."""
    groups = {}
    for value, cluster in zip(values, clusters, strict=True):
        groups.setdefault(cluster, []).append(value)
    names = sorted(groups)
    generator = random.Random(seed)
    draws = []
    for _ in range(samples):
        picked = [v for name in generator.choices(names, k=len(names)) for v in groups[name]]
        draws.append(statistics.fmean(picked))
    draws.sort()
    return [draws[int(0.025 * samples)], draws[int(0.975 * samples) - 1]]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--split", default="val", help="manifest split of the references (default val)")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261130)
    args = parser.parse_args(argv)

    started = time.perf_counter()
    rows = [row for row in load_manifest(args.manifest) if row["split"] == args.split]
    pairs = []
    for row in rows:
        for index, reference in enumerate(row["references"]):
            result = role_swap(reference)
            if result and result[0] != result[1]:
                others = [r for j, r in enumerate(row["references"]) if j != index]
                pairs.append({"image_id": row["image_id"], "image_path": row["image_path"], "original": result[0],
                              "swapped": result[1], "others": others})
    print(f"{len(pairs)} swappable references from {len(rows)} {args.split} images", flush=True)

    _, sentence_bleu, smoothing_class, tokenize = _load_bleu()
    meteor = _load_meteor()
    smoothing = smoothing_class(epsilon=0.1).method1
    scores = {kind: {metric: [] for metric in METRICS} for kind in ("original", "swapped")}
    refs = [[tokenize(r.lower()) for r in pair["others"]] for pair in pairs]
    for kind in ("original", "swapped"):
        hypotheses = [tokenize(pair[kind].lower()) for pair in pairs]
        scores[kind]["cider_d"] = cider_d(refs, hypotheses)
        for ref, hypothesis in zip(refs, hypotheses, strict=True):
            scores[kind]["bleu4_sentence"].append(float(sentence_bleu(
                ref, hypothesis, weights=(0.25,) * 4, smoothing_function=smoothing, auto_reweigh=False)))
            scores[kind]["meteor"].append(float(meteor(ref, hypothesis)))
    from captionbench.clipscore import clipscore
    from captionbench.semantic import semantic_scores

    keys = [f"{pair['image_id']}#{n}" for n, pair in enumerate(pairs)]
    clip, clip_provenance = clipscore({key: pair["image_path"] for key, pair in zip(keys, pairs, strict=True)},
                                      {kind: {key: pair[kind] for key, pair in zip(keys, pairs, strict=True)}
                                       for kind in ("original", "swapped")})
    semantic_cache = {}
    for kind in ("original", "swapped"):
        scores[kind]["clipscore"] = [clip[kind][key] for key in keys]
        values, semantic_provenance = semantic_scores([pair[kind] for pair in pairs],
                                                      [pair["others"] for pair in pairs], cache=semantic_cache)
        for metric in ("bertscore_f1", "sbert_cosine", "nli_entailment"):
            scores[kind][metric] = [value[metric] for value in values]

    def win(a, b):
        return 1.0 if a > b else 0.5 if a == b else 0.0

    summary = {}
    for metric in METRICS:
        wins = [win(a, b) for a, b in zip(scores["original"][metric], scores["swapped"][metric], strict=True)]
        drops = [a - b for a, b in zip(scores["original"][metric], scores["swapped"][metric], strict=True)]
        summary[metric] = {"prefers_original": statistics.fmean(wins),
                           "ci95": cluster_bootstrap(wins, [pair["image_id"] for pair in pairs], args.bootstrap,
                                                     args.seed),
                           "ties": sum(w == 0.5 for w in wins), "mean_drop": statistics.fmean(drops)}
    examples = [{"original": pair["original"], "swapped": pair["swapped"]}
                for pair in random.Random(args.seed).sample(pairs, min(12, len(pairs)))]
    result = {"schema": "captionbench-role-swap/v1", "split": args.split, "images": len(rows),
              "pairs": len(pairs), "images_with_a_pair": len({pair["image_id"] for pair in pairs}),
              "rule": "swap the two entity words; exactly two, different, a verb-like word between, "
                      "no and/or/with/comma between",
              "entities": sorted(ENTITIES), "summary": summary,
              "interval": "95% cluster bootstrap over images (all pairs of a drawn image are kept)",
              "examples_note": "rule-made sentences from the Flickr8k references; kept out of the public repository",
              "provenance": {"clipscore": clip_provenance, "semantic": semantic_provenance},
              "seconds": round(time.perf_counter() - started, 1)}
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "role-swap.json").write_text(json.dumps(result, indent=1, default=str) + "\n", encoding="utf-8")
    lines = [f"# Role-swap check ({'validation' if args.split == 'val' else args.split} images)", "",
             f"{len(pairs)} reference sentences from {result['images_with_a_pair']} images, each with its two "
             "entities swapped. Share of pairs where the metric scores the original higher (0.5 = blind to the swap). "
             "Ties count one half.", "",
             "| Metric | Prefers original | 95% CI | Ties | Mean drop |", "|---|---|---|---|---|"]
    for metric, entry in summary.items():
        lines.append(f"| {metric} | {entry['prefers_original']:.3f} | [{entry['ci95'][0]:.3f}, {entry['ci95'][1]:.3f}] "
                     f"| {entry['ties']} | {entry['mean_drop']:+.4f} |")
    (output / "role-swap.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    if args.split == "val":  # sealed splits print no sentences
        print(json.dumps(examples, indent=1))


if __name__ == "__main__":
    main()
