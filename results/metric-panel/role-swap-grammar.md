# Role swap on grammatical swaps (validation references)

177 of 199 swapped sentences were labelled grammatical. Share of pairs in which the score prefers the original. Ties count one half. 95% cluster bootstrap over images.

| Score | All pairs | Grammatical pairs |
|---|---|---|
| bleu4_sentence | 0.769 [0.716, 0.815] | 0.766 [0.711, 0.813] |
| meteor | 0.784 [0.727, 0.833] | 0.780 [0.724, 0.832] |
| cider_d | 0.847 [0.792, 0.896] | 0.833 [0.769, 0.884] |
| clipscore | 0.693 [0.612, 0.770] | 0.695 [0.613, 0.772] |
| bertscore_f1 | 0.920 [0.872, 0.956] | 0.910 [0.860, 0.951] |
| sbert_cosine | 0.744 [0.673, 0.806] | 0.746 [0.677, 0.810] |
| nli_entailment | 0.834 [0.777, 0.887] | 0.842 [0.777, 0.895] |
| refclipscore | 0.709 [0.644, 0.770] | 0.712 [0.646, 0.775] |
| fusion | 0.889 [0.839, 0.933] | 0.876 [0.824, 0.924] |

- R1 (CLIPScore below 0.75 on the grammatical subset): held
- R2 (F at 0.85 or more on the grammatical subset): held
- R3 (F minus CLIPScore above 0.10 on the grammatical subset): held
