# Paraphrase control (P5, training references)

109 pairs from 80 images. Share of pairs in which the score prefers the first text to the second. Ties count one half. 95% cluster bootstrap over images.

| Score | Passive over swap | Original over swap | Original over passive |
|---|---|---|---|
| bleu4_sentence | 0.344 [0.237, 0.447] | 0.853 [0.788, 0.906] | 0.927 [0.876, 0.972] |
| meteor | 0.284 [0.200, 0.375] | 0.817 [0.745, 0.876] | 0.826 [0.747, 0.894] |
| cider_d | 0.257 [0.168, 0.352] | 0.853 [0.784, 0.912] | 0.853 [0.774, 0.924] |
| clipscore | 0.541 [0.432, 0.653] | 0.670 [0.571, 0.766] | 0.688 [0.607, 0.769] |
| bertscore_f1 | 0.569 [0.467, 0.673] | 0.972 [0.934, 1.000] | 0.936 [0.886, 0.980] |
| sbert_cosine | 0.358 [0.273, 0.445] | 0.798 [0.714, 0.874] | 0.780 [0.703, 0.850] |
| nli_entailment | 0.908 [0.853, 0.957] | 0.899 [0.843, 0.949] | 0.211 [0.134, 0.289] |
| refclipscore | 0.431 [0.327, 0.542] | 0.798 [0.706, 0.884] | 0.862 [0.792, 0.924] |
| fusion | 0.523 [0.420, 0.627] | 0.945 [0.896, 0.982] | 0.936 [0.888, 0.980] |

P5 (pre-registered): the passive-over-swap share of F is below 0.70 and that of BERTScore F1 is below 0.60. Both must hold.
- fusion: 0.523, limit 0.70, holds
- bertscore_f1: 0.569, limit 0.60, holds
Result: P5 held.
