# Role swap on grammatical swaps only

Status: protocol frozen on November 30, 2026, before any label or per-pair score exists.
The owner asked for this check on November 30, 2026, before the final presentation.
The "Results" section comes after the run. The sections above it do not change after the freeze commit.

## Why this check exists

The role-swap test swaps the two people or animals in a reference sentence. "A dog chases a man" becomes "A man chases a dog".
Some swaps also break the form of the sentence. "Two men watch a dog" becomes "Two dog watch a men".
A score can then prefer the original sentence for its form, not for who does what.
This check repeats the role-swap test on the swaps that keep a correct sentence form.

## Data

- **Pairs.** The 199 role-swap pairs of `results/metric-panel/role-swap.json`: the references of the 1,000 validation images, with the rule of `scripts/role_swap_check.py`.
- **Scores.** The nine scores of `scripts/stage4_scoring.py`: sentence BLEU-4, METEOR, CIDEr-D, CLIPScore, BERTScore F1, sentence-embedding cosine, NLI entailment, RefCLIPScore, and F.
  CLIPScore uses the image. The reference metrics use the other four references. Every score of a pair comes from the run on all 199 pairs, so CIDEr-D keeps the same image set.
- **Value.** The share of pairs in which the score prefers the original. Ties count one half.
  The interval is a 95% cluster bootstrap over images (2,000 resamples, seed 20261130).

## Labels

The assistant labels each of the 199 swapped sentences before any per-pair score exists. Only the aggregate file `role-swap.json` exists now.
A swapped sentence is **grammatical** when a fluent reader accepts its form, even if the scene is strange. "A horse rides a man" is grammatical.
A swapped sentence is **not grammatical** when the swap breaks one of these:

1. **Number.** A plural word now stands next to a singular noun, as in "Two dog".
2. **Pronoun.** A pronoun no longer fits its noun in gender or number, as in "a man waves her hat".
3. **Noun phrase.** The new noun sits in a compound or after a word that only fits the old noun, as in "a poodle man" or "a man saddle".

Labels stay in `outputs/role-swap-grammar/labels.json`, outside git, because they sit next to Flickr8k text.

## Predictions

| ID | Prediction |
|---|---|
| R1 | On the grammatical pairs, CLIPScore prefers the original in less than 0.75 of pairs |
| R2 | On the grammatical pairs, F prefers the original in 0.85 or more of pairs |
| R3 | On the grammatical pairs, F minus CLIPScore is more than 0.10 |

## Decision rule

- If R1 holds, the slide that calls CLIPScore "almost blind to who did what" stays as it is.
- If R1 misses, that slide shows both numbers. The talk then says that broken sentences explain part of the full-set result.
- The backup slide reports all nine scores on both sets, held or missed, in the same voice.

## Results

The run happened on November 30, 2026, after the freeze commit (cda3ced). Details: `results/metric-panel/role-swap-grammar.json`.

- **Labels.** 177 of 199 swapped sentences are grammatical. The other 22 break a pronoun (11), a noun phrase (9), or number (2).
- **Check.** On all 199 pairs, the nine shares are equal to `role-swap.json` and `fusion.json`.
- **R1 held.** CLIPScore: 0.695 [0.613, 0.772] on the grammatical pairs, against 0.693 [0.612, 0.770] on all pairs.
- **R2 held.** F: 0.876 [0.824, 0.924], against 0.889 [0.839, 0.933].
- **R3 held.** F minus CLIPScore is 0.181.
- **Other scores.** BERTScore F1 0.910 [0.860, 0.951], RefCLIPScore 0.712 [0.646, 0.775], CIDEr-D 0.833 [0.769, 0.884].
- **Reading.** Broken sentence forms do not explain the low CLIPScore share. Every share moves by 0.014 or less.
- **Correction.** The example "Two men watch a dog" in "Why this check exists" cannot occur: the rule swaps singular words only. The two number breaks come from references that already pair "two" with a singular noun.
