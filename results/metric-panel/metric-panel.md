# Metric panel (exploratory, confirmation images)

Own-image preference: share of donor comparisons in which the caption scores higher on its own image (0.5 = no preference). Object-swap preference: share of N1-changed captions in which the original caption scores higher on the own image. Ties count one half. 95% image bootstrap intervals.

| Metric | Family | Own image: decoders | Own image: BLIP | Object swap: decoders | Blind share: decoders |
|---|---|---|---|---|---|
| bleu4_sentence | n-gram | 0.889 [0.868, 0.910] | 0.899 [0.877, 0.919] | 0.722 [0.692, 0.752] | 0.227 |
| meteor | n-gram and synonyms | 0.899 [0.880, 0.916] | 0.913 [0.893, 0.931] | 0.722 [0.693, 0.749] | 0.426 |
| cider_d | n-gram (tf-idf) | 0.937 [0.922, 0.951] | 0.958 [0.944, 0.970] | 0.718 [0.690, 0.747] | 0.076 |
| clipscore | image-text embedding | 0.973 [0.963, 0.981] | 0.980 [0.968, 0.988] | 0.812 [0.786, 0.838] | 0.609 |
| bertscore_f1 | token embeddings vs references | 0.923 [0.905, 0.939] | 0.931 [0.911, 0.948] | 0.753 [0.727, 0.780] | 0.672 |
| sbert_cosine | sentence embedding vs references | 0.970 [0.960, 0.978] | 0.978 [0.970, 0.986] | 0.814 [0.787, 0.840] | 0.238 |
| nli_entailment | NLI cross-encoder vs references | 0.897 [0.876, 0.914] | 0.933 [0.912, 0.952] | 0.766 [0.738, 0.792] | 0.082 |

| Metric | Own image: grid arms | Own image: box arms | Object swap: grid arms | Object swap: box arms |
|---|---|---|---|---|
| bleu4_sentence | 0.899 [0.877, 0.919] | 0.880 [0.854, 0.903] | 0.754 [0.720, 0.788] | 0.683 [0.645, 0.722] |
| meteor | 0.909 [0.892, 0.926] | 0.888 [0.866, 0.908] | 0.755 [0.722, 0.790] | 0.679 [0.642, 0.716] |
| cider_d | 0.941 [0.924, 0.956] | 0.933 [0.917, 0.948] | 0.770 [0.736, 0.806] | 0.654 [0.620, 0.690] |
| clipscore | 0.979 [0.970, 0.986] | 0.967 [0.954, 0.977] | 0.861 [0.828, 0.889] | 0.745 [0.709, 0.781] |
| bertscore_f1 | 0.930 [0.911, 0.947] | 0.917 [0.897, 0.935] | 0.796 [0.763, 0.829] | 0.693 [0.657, 0.726] |
| sbert_cosine | 0.974 [0.965, 0.982] | 0.965 [0.954, 0.975] | 0.866 [0.835, 0.894] | 0.749 [0.713, 0.784] |
| nli_entailment | 0.901 [0.880, 0.920] | 0.892 [0.870, 0.911] | 0.801 [0.768, 0.832] | 0.718 [0.681, 0.753] |
