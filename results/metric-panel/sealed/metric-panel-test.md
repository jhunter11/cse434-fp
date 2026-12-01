# Metric panel (sealed test, test1000)

Own-image preference: share of donor comparisons in which the caption scores higher on its own image (0.5 = no preference). Object-swap preference: share of N1-changed captions in which the original caption scores higher on the own image. Ties count one half. 95% image bootstrap intervals.

| Metric | Family | Own image: decoders | Own image: BLIP | Object swap: decoders | Blind share: decoders |
|---|---|---|---|---|---|
| bleu4_sentence | n-gram | 0.894 [0.886, 0.903] | n/a | 0.730 [0.718, 0.743] | 0.252 |
| meteor | n-gram and synonyms | 0.899 [0.891, 0.907] | n/a | 0.748 [0.735, 0.760] | 0.435 |
| cider_d | n-gram (tf-idf) | 0.939 [0.933, 0.945] | n/a | 0.733 [0.720, 0.745] | 0.083 |
| clipscore | image-text embedding | 0.980 [0.977, 0.983] | n/a | 0.825 [0.813, 0.837] | 0.605 |
| bertscore_f1 | token embeddings vs references | 0.923 [0.915, 0.931] | n/a | 0.762 [0.750, 0.775] | 0.685 |
| sbert_cosine | sentence embedding vs references | 0.974 [0.971, 0.978] | n/a | 0.838 [0.828, 0.849] | 0.239 |
| nli_entailment | NLI cross-encoder vs references | 0.897 [0.888, 0.904] | n/a | 0.785 [0.773, 0.797] | 0.080 |

| Metric | Own image: grid arms | Own image: box arms | Object swap: grid arms | Object swap: box arms |
|---|---|---|---|---|
| bleu4_sentence | 0.904 [0.896, 0.912] | 0.885 [0.875, 0.894] | 0.767 [0.752, 0.781] | 0.686 [0.671, 0.701] |
| meteor | 0.906 [0.898, 0.914] | 0.891 [0.882, 0.900] | 0.787 [0.773, 0.801] | 0.702 [0.688, 0.717] |
| cider_d | 0.946 [0.940, 0.952] | 0.932 [0.924, 0.938] | 0.775 [0.759, 0.790] | 0.682 [0.666, 0.698] |
| clipscore | 0.982 [0.979, 0.985] | 0.978 [0.975, 0.982] | 0.865 [0.851, 0.878] | 0.778 [0.763, 0.792] |
| bertscore_f1 | 0.929 [0.921, 0.937] | 0.917 [0.909, 0.925] | 0.797 [0.782, 0.812] | 0.720 [0.705, 0.734] |
| sbert_cosine | 0.977 [0.974, 0.981] | 0.971 [0.967, 0.975] | 0.879 [0.867, 0.891] | 0.789 [0.775, 0.804] |
| nli_entailment | 0.902 [0.894, 0.910] | 0.891 [0.881, 0.899] | 0.819 [0.805, 0.833] | 0.744 [0.730, 0.759] |
