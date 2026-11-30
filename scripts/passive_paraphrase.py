"""Passive paraphrase: the meaning-keeping partner of a role swap (stage 4, prediction P5).

A role swap ("A man chases a dog" -> "A dog chases a man") keeps the words and
changes the meaning. The passive ("A dog is chased by a man") keeps the meaning
and changes the word order. A score that reads meaning should prefer the passive
over the role swap. A score that matches word order should prefer the role swap.

The rule is strict on purpose. It converts a sentence only when all of these hold:

* the role-swap rule of ``role_swap_check.py`` applies to it;
* the sentence starts with the first noun phrase: "a", "an" or "the", at most
  three modifier words, the first entity word, and optionally one "in" phrase
  of at most four words ("a man in a red shirt");
* the verb follows: a known transitive verb in the present tense ("chases"), or
  "is" and its "-ing" form ("is chasing");
* the second noun phrase follows at once: "a", "an" or "the", at most three
  modifier words, and the second entity word;
* the sentence ends after the second entity word, or goes on with a full stop,
  a comma, or a preposition from a fixed list.

Everything else is skipped. The passive is "<second noun phrase> is [being]
<past participle> by <first noun phrase> <rest>". An "in" phrase right after the
second entity word ("a man in a wheelchair") usually describes that entity, so it
moves with the second noun phrase, unless it holds "his", "her", "its" or
"their". The verb list and the
participle table are fixed in the stage-4 protocol (``docs/stage4-sealed.md``)
before any score of a passive sentence exists.

Example (prints a seeded sample for the grammar check; it scores nothing):
    python scripts/passive_paraphrase.py --manifest data/flickr8k.jsonl --split train --sample 50
"""

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from role_swap_check import ENTITIES, WORD, join, role_swap  # noqa: E402

DETERMINERS = {"a", "an", "the"}
FUNCTION_WORDS = DETERMINERS | {
    "about", "across", "after", "along", "another", "are", "around", "as", "at", "before", "behind", "beside",
    "by", "down", "for", "from", "her", "his", "in", "into", "is", "its", "near", "of", "off", "on", "one",
    "onto", "out", "over", "some", "that", "their", "through", "to", "toward", "towards", "under", "up",
    "which", "while", "who", "with"}
TAIL_STARTS = {".", "!", ",", "across", "along", "at", "behind", "beside", "during", "in", "inside", "near", "on",
               "outside", "over", "through", "under", "while"}
PHRASE_ENDS = TAIL_STARTS | {"around", "as", "by", "down", "for", "from", "into", "onto", "to", "toward", "towards",
                             "up"}
POSSESSIVES = {"her", "his", "its", "their"}
MAX_MODIFIERS = 3

IRREGULAR = {"beat": "beaten", "bite": "bitten", "catch": "caught", "drive": "driven", "feed": "fed",
             "fight": "fought", "hit": "hit", "hold": "held", "lead": "led", "ride": "ridden", "see": "seen",
             "shake": "shaken", "spin": "spun", "swing": "swung", "take": "taken", "teach": "taught",
             "throw": "thrown"}
DOUBLED = {"drag": "dragged", "grab": "grabbed", "hug": "hugged", "jab": "jabbed", "nip": "nipped",
           "pat": "patted", "pet": "petted", "pin": "pinned", "rub": "rubbed", "stab": "stabbed", "tag": "tagged",
           "tap": "tapped", "trip": "tripped", "tug": "tugged"}
REGULAR = {"approach", "attack", "bathe", "block", "brush", "carry", "chase", "comfort", "cradle", "dry",
           "embrace", "escort", "examine", "face", "fetch", "film", "follow", "greet", "groom", "guide", "help",
           "herd", "hose", "inspect", "interview", "kick", "kiss", "lick", "lift", "nudge", "nuzzle", "observe",
           "photograph", "pinch", "poke", "protect", "pull", "punch", "push", "rescue", "restrain", "retrieve",
           "scold", "shove", "sniff", "spray", "squirt", "support", "tackle", "tickle", "toss", "touch", "train",
           "walk", "wash", "watch", "wrestle"}
VERBS = REGULAR | set(IRREGULAR) | set(DOUBLED)


def base_of_present(word):
    """'chases' -> 'chase', 'carries' -> 'carry', 'kisses' -> 'kiss'. None when no known verb fits."""
    candidates = []
    if word.endswith("ies"):
        candidates.append(word[:-3] + "y")
    if word.endswith("es"):
        candidates.append(word[:-2])
    if word.endswith("s"):
        candidates.append(word[:-1])
    return next((base for base in candidates if base in VERBS), None)


def base_of_progressive(word):
    """'chasing' -> 'chase', 'hugging' -> 'hug', 'pushing' -> 'push'. None when no known verb fits."""
    if not word.endswith("ing") or len(word) < 5:
        return None
    stem = word[:-3]
    candidates = [stem, stem + "e"]
    if len(stem) > 2 and stem[-1] == stem[-2]:
        candidates.append(stem[:-1])
    return next((base for base in candidates if base in VERBS), None)


def participle(base):
    if base in IRREGULAR:
        return IRREGULAR[base]
    if base in DOUBLED:
        return DOUBLED[base]
    if base.endswith("e"):
        return base + "d"
    if base.endswith("y") and base[-2] not in "aeiou":
        return base[:-1] + "ied"
    return base + "ed"


def modifiers_ok(words):
    return len(words) <= MAX_MODIFIERS and all(w.isalpha() and w not in FUNCTION_WORDS for w in words)


def passive(sentence):
    """Return (original, passive) rebuilt with the role-swap token join, or None when the strict rule does not apply."""
    if role_swap(sentence) is None:
        return None
    tokens = WORD.findall(sentence)
    lower = [token.lower() for token in tokens]
    first, second = [index for index, token in enumerate(lower) if token in ENTITIES]
    if lower[0] not in DETERMINERS or not modifiers_ok(lower[1:first]):
        return None
    verb_at = first + 1
    if lower[verb_at] == "in":
        verb_at = next((j for j in range(first + 2, second) if find_verb(lower, j)), None)
        if verb_at is None or not in_phrase_ok(lower[first + 2:verb_at]):
            return None
    found = find_verb(lower, verb_at)
    if found is None:
        return None
    base, progressive, det_at = found
    if det_at >= second or lower[det_at] not in DETERMINERS or not modifiers_ok(lower[det_at + 1:second]):
        return None
    tail = tokens[second + 1:]
    if tail and tail[0].lower() not in TAIL_STARTS:
        return None
    first_phrase = [lower[0], *tokens[1:verb_at]]
    second_phrase = tokens[det_at:second + 1]
    if tail and tail[0].lower() == "in":
        end = next((j for j in range(1, len(tail)) if not tail[j].isalpha() or tail[j].lower() in PHRASE_ENDS),
                   len(tail))
        if not POSSESSIVES & {t.lower() for t in tail[:end]}:
            second_phrase, tail = [*second_phrase, *tail[:end]], tail[end:]
    head = second_phrase[0].capitalize() if tokens[0][:1].isupper() else second_phrase[0].lower()
    verb = ["is", "being", participle(base)] if progressive else ["is", participle(base)]
    return join(tokens), join([head, *second_phrase[1:], *verb, "by", *first_phrase, *tail])


def find_verb(lower, at):
    """(base, progressive, index after the verb) when a verb starts at index `at`, else None."""
    if at >= len(lower):
        return None
    if lower[at] == "is" and at + 1 < len(lower) and base_of_progressive(lower[at + 1]):
        return base_of_progressive(lower[at + 1]), True, at + 2
    if lower[at] != "is" and base_of_present(lower[at]):
        return base_of_present(lower[at]), False, at + 1
    return None


def in_phrase_ok(words):
    """'a red shirt', 'black shorts': at most four words, an optional determiner, then content words."""
    if words and words[0] in DETERMINERS:
        words = words[1:]
    return 1 <= len(words) <= MAX_MODIFIERS + 1 and modifiers_ok(words[:-1]) and modifiers_ok(words[-1:])


def train_pairs(rows):
    """One record per convertible reference: image, reference index, original, role swap, passive, other references."""
    out = []
    for row in rows:
        for index, reference in enumerate(row["references"]):
            swapped, converted = role_swap(reference), passive(reference)
            if swapped and converted and swapped[0] != swapped[1]:
                others = [r for j, r in enumerate(row["references"]) if j != index]
                out.append({"image_id": row["image_id"], "image_path": row["image_path"], "index": index,
                            "original": swapped[0], "swap": swapped[1], "passive": converted[1],
                            "others": others})
    return out


def main(argv=None):
    from captionbench.data import load_manifest

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--split", default="train")
    parser.add_argument("--sample", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20261130)
    args = parser.parse_args(argv)
    rows = [row for row in load_manifest(args.manifest) if row["split"] == args.split]
    pairs = train_pairs(rows)
    swappable = sum(1 for row in rows for r in row["references"] if (s := role_swap(r)) and s[0] != s[1])
    print(f"{args.split}: {len(rows)} images, {swappable} role-swap pairs, {len(pairs)} with a passive paraphrase")
    for n, pair in enumerate(random.Random(args.seed).sample(pairs, min(args.sample, len(pairs))), 1):
        print(f"{n:2d}. {pair['original']}\n    passive: {pair['passive']}\n    swap:    {pair['swap']}")


if __name__ == "__main__":
    main()
