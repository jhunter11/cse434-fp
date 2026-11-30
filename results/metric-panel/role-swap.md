# Role-swap check (validation images)

199 reference sentences from 94 images, each with its two entities swapped. Share of pairs where the metric scores the original higher (0.5 = blind to the swap). Ties count one half.

| Metric | Prefers original | 95% CI | Ties | Mean drop |
|---|---|---|---|---|
| bleu4_sentence | 0.769 | [0.716, 0.815] | 62 | +0.0542 |
| meteor | 0.784 | [0.727, 0.833] | 48 | +0.0461 |
| cider_d | 0.847 | [0.792, 0.896] | 15 | +0.1133 |
| clipscore | 0.693 | [0.612, 0.770] | 0 | +0.0138 |
| bertscore_f1 | 0.920 | [0.872, 0.956] | 0 | +0.0527 |
| sbert_cosine | 0.744 | [0.673, 0.806] | 0 | +0.0127 |
| nli_entailment | 0.834 | [0.777, 0.887] | 0 | +0.3187 |
