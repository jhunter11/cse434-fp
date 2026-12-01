# Role-swap check (test images)

159 reference sentences from 93 images, each with its two entities swapped. Share of pairs where the metric scores the original higher (0.5 = blind to the swap). Ties count one half.

| Metric | Prefers original | 95% CI | Ties | Mean drop |
|---|---|---|---|---|
| bleu4_sentence | 0.730 | [0.664, 0.790] | 54 | +0.0378 |
| meteor | 0.679 | [0.604, 0.743] | 56 | +0.0233 |
| cider_d | 0.755 | [0.681, 0.820] | 8 | +0.0698 |
| clipscore | 0.660 | [0.573, 0.741] | 0 | +0.0097 |
| bertscore_f1 | 0.887 | [0.834, 0.935] | 0 | +0.0364 |
| sbert_cosine | 0.736 | [0.654, 0.806] | 0 | +0.0137 |
| nli_entailment | 0.736 | [0.658, 0.813] | 0 | +0.2264 |
