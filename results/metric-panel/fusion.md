# Fusion check (exploratory)

Share of pairs where the score prefers the correct side (0.5 = blind). Ties count one half. 95% bootstrap intervals over images.

| Score | Own image | Object swap | Role swap |
|---|---|---|---|
| CLIPScore | 0.973 [0.963, 0.981] | 0.812 [0.785, 0.838] | 0.693 [0.612, 0.770] |
| BERTScore F1 | 0.923 [0.905, 0.939] | 0.753 [0.727, 0.781] | 0.920 [0.872, 0.956] |
| RefCLIPScore | 0.979 [0.972, 0.985] | 0.818 [0.792, 0.843] | 0.709 [0.644, 0.770] |
| Fusion z(CLIP) + z(BERT) | 0.974 [0.965, 0.982] | 0.816 [0.790, 0.840] | 0.889 [0.839, 0.933] |

Success rule (pre-registered): fusion within 0.02 of the best single panel metric on every test. Result: fails.

- own_image: fusion 0.974, best single 0.973, pass
- object_swap: fusion 0.816, best single 0.814, pass
- role_swap: fusion 0.889, best single 0.920, fail
