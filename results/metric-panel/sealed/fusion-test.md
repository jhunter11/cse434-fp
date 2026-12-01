# Fusion check (sealed test)

Share of pairs where the score prefers the correct side (0.5 = blind). Ties count one half. 95% bootstrap intervals over images.

| Score | Own image | Object swap | Role swap |
|---|---|---|---|
| CLIPScore | 0.980 [0.977, 0.983] | 0.825 [0.813, 0.837] | 0.660 [0.573, 0.741] |
| BERTScore F1 | 0.923 [0.915, 0.931] | 0.762 [0.750, 0.775] | 0.887 [0.834, 0.935] |
| RefCLIPScore | 0.984 [0.982, 0.986] | 0.836 [0.825, 0.846] | 0.648 [0.560, 0.731] |
| Fusion z(CLIP) + z(BERT) | 0.981 [0.978, 0.984] | 0.833 [0.823, 0.844] | 0.830 [0.767, 0.888] |

Success rule (pre-registered): fusion within 0.02 of the best single panel metric on every test. Result: fails.

- own_image: fusion 0.981, best single 0.980, pass
- object_swap: fusion 0.833, best single 0.838, pass
- role_swap: fusion 0.830, best single 0.887, fail
