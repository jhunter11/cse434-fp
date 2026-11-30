# Sealed test against confirmation

| Contrast | Decode | Metric | Test | Test 95% CI | Confirmation | Confirmation 95% CI | Label |
|---|---|---|---:|---|---:|---|---|
| C - P | greedy | meteor | -0.006 | [-0.011, -0.001] | -0.008 | [-0.021, +0.004] | New effect |
| C - P | greedy | cider_d | -0.018 | [-0.033, -0.002] | +0.003 | [-0.036, +0.042] | New effect |
| C - P | greedy | clipscore | -0.002 | [-0.004, +0.001] | -0.008 | [-0.013, -0.003] | Weakened |
| C - P | greedy | bleu4_sentence | -0.008 | [-0.014, -0.002] | +0.002 | [-0.012, +0.017] | New effect |
| C - P | beam3 | meteor | -0.002 | [-0.007, +0.003] | -0.004 | [-0.015, +0.007] | Still no effect |
| C - P | beam3 | cider_d | -0.009 | [-0.024, +0.007] | -0.017 | [-0.051, +0.018] | Still no effect |
| C - P | beam3 | clipscore | -0.004 | [-0.006, -0.002] | -0.006 | [-0.011, -0.001] | Held |
| C - P | beam3 | bleu4_sentence | -0.003 | [-0.009, +0.003] | -0.012 | [-0.025, +0.001] | Still no effect |
| G - C | greedy | meteor | -0.001 | [-0.006, +0.003] | +0.004 | [-0.006, +0.014] | Still no effect |
| G - C | greedy | cider_d | -0.007 | [-0.020, +0.006] | -0.002 | [-0.036, +0.035] | Still no effect |
| G - C | greedy | clipscore | -0.001 | [-0.003, +0.001] | +0.005 | [+0.000, +0.009] | Reversed |
| G - C | greedy | bleu4_sentence | -0.001 | [-0.006, +0.004] | -0.001 | [-0.014, +0.011] | Still no effect |
| G - C | beam3 | meteor | +0.001 | [-0.004, +0.005] | +0.011 | [+0.001, +0.020] | Weakened |
| G - C | beam3 | cider_d | -0.006 | [-0.020, +0.008] | +0.039 | [+0.010, +0.065] | Reversed |
| G - C | beam3 | clipscore | +0.000 | [-0.001, +0.002] | +0.002 | [-0.002, +0.007] | Still no effect |
| G - C | beam3 | bleu4_sentence | -0.004 | [-0.009, +0.001] | +0.013 | [+0.003, +0.023] | Reversed |
| BC - C | greedy | meteor | -0.015 | [-0.021, -0.009] | -0.012 | [-0.026, +0.002] | New effect |
| BC - C | greedy | cider_d | -0.056 | [-0.075, -0.036] | -0.084 | [-0.127, -0.041] | Held |
| BC - C | greedy | clipscore | -0.014 | [-0.016, -0.011] | -0.019 | [-0.026, -0.013] | Held |
| BC - C | greedy | bleu4_sentence | -0.015 | [-0.022, -0.007] | -0.024 | [-0.041, -0.007] | Held |
| BC - C | beam3 | meteor | -0.015 | [-0.020, -0.009] | -0.020 | [-0.033, -0.008] | Held |
| BC - C | beam3 | cider_d | -0.055 | [-0.074, -0.035] | -0.052 | [-0.096, -0.010] | Held |
| BC - C | beam3 | clipscore | -0.012 | [-0.015, -0.009] | -0.015 | [-0.021, -0.009] | Held |
| BC - C | beam3 | bleu4_sentence | -0.014 | [-0.021, -0.007] | -0.018 | [-0.034, -0.001] | Held |
| BG - BC | greedy | meteor | +0.002 | [-0.002, +0.007] | +0.002 | [-0.008, +0.012] | Still no effect |
| BG - BC | greedy | cider_d | +0.007 | [-0.008, +0.021] | +0.002 | [-0.034, +0.038] | Still no effect |
| BG - BC | greedy | clipscore | +0.003 | [+0.001, +0.006] | +0.007 | [+0.002, +0.012] | Held |
| BG - BC | greedy | bleu4_sentence | +0.001 | [-0.004, +0.007] | +0.004 | [-0.010, +0.017] | Still no effect |
| BG - BC | beam3 | meteor | -0.000 | [-0.005, +0.004] | +0.010 | [+0.000, +0.021] | Reversed |
| BG - BC | beam3 | cider_d | +0.003 | [-0.012, +0.017] | +0.014 | [-0.019, +0.049] | Still no effect |
| BG - BC | beam3 | clipscore | +0.002 | [-0.000, +0.004] | +0.003 | [-0.001, +0.008] | Still no effect |
| BG - BC | beam3 | bleu4_sentence | -0.002 | [-0.007, +0.004] | +0.016 | [+0.005, +0.029] | Reversed |
| BGK - BG | greedy | meteor | -0.005 | [-0.010, +0.001] | -0.005 | [-0.016, +0.007] | Still no effect |
| BGK - BG | greedy | cider_d | -0.019 | [-0.036, -0.002] | +0.009 | [-0.029, +0.049] | New effect |
| BGK - BG | greedy | clipscore | -0.006 | [-0.009, -0.004] | -0.006 | [-0.012, +0.001] | New effect |
| BGK - BG | greedy | bleu4_sentence | -0.004 | [-0.010, +0.002] | -0.004 | [-0.017, +0.011] | Still no effect |
| BGK - BG | beam3 | meteor | -0.002 | [-0.007, +0.004] | -0.005 | [-0.015, +0.005] | Still no effect |
| BGK - BG | beam3 | cider_d | -0.012 | [-0.030, +0.004] | +0.007 | [-0.033, +0.044] | Still no effect |
| BGK - BG | beam3 | clipscore | -0.005 | [-0.008, -0.002] | -0.002 | [-0.008, +0.004] | New effect |
| BGK - BG | beam3 | bleu4_sentence | -0.003 | [-0.009, +0.004] | -0.008 | [-0.021, +0.006] | Still no effect |
| BG - G | greedy | meteor | -0.012 | [-0.018, -0.005] | -0.013 | [-0.028, +0.001] | New effect |
| BG - G | greedy | cider_d | -0.042 | [-0.062, -0.021] | -0.080 | [-0.130, -0.032] | Held |
| BG - G | greedy | clipscore | -0.009 | [-0.012, -0.006] | -0.017 | [-0.024, -0.009] | Held |
| BG - G | greedy | bleu4_sentence | -0.013 | [-0.020, -0.005] | -0.019 | [-0.035, -0.002] | Held |
| BG - G | beam3 | meteor | -0.016 | [-0.022, -0.009] | -0.021 | [-0.034, -0.007] | Held |
| BG - G | beam3 | cider_d | -0.046 | [-0.067, -0.025] | -0.077 | [-0.125, -0.031] | Held |
| BG - G | beam3 | clipscore | -0.010 | [-0.013, -0.007] | -0.014 | [-0.020, -0.008] | Held |
| BG - G | beam3 | bleu4_sentence | -0.012 | [-0.020, -0.004] | -0.015 | [-0.031, +0.001] | New effect |
| GR - G | greedy | meteor | +0.000 | [-0.004, +0.005] | -0.003 | [-0.014, +0.008] | Still no effect |
| GR - G | greedy | cider_d | +0.005 | [-0.010, +0.020] | -0.035 | [-0.069, -0.002] | Reversed |
| GR - G | greedy | clipscore | +0.001 | [-0.001, +0.004] | -0.005 | [-0.010, +0.000] | Still no effect |
| GR - G | greedy | bleu4_sentence | +0.002 | [-0.004, +0.007] | -0.012 | [-0.024, +0.002] | Still no effect |
| GR - G | beam3 | meteor | -0.000 | [-0.005, +0.004] | -0.011 | [-0.022, -0.002] | Weakened |
| GR - G | beam3 | cider_d | +0.003 | [-0.012, +0.017] | -0.025 | [-0.060, +0.008] | Still no effect |
| GR - G | beam3 | clipscore | -0.000 | [-0.002, +0.002] | -0.007 | [-0.012, -0.002] | Weakened |
| GR - G | beam3 | bleu4_sentence | +0.002 | [-0.003, +0.008] | -0.006 | [-0.019, +0.007] | Still no effect |
| GB - GR | greedy | meteor | -0.000 | [-0.005, +0.005] | +0.009 | [-0.001, +0.020] | Still no effect |
| GB - GR | greedy | cider_d | -0.021 | [-0.038, -0.003] | +0.028 | [-0.008, +0.064] | New effect |
| GB - GR | greedy | clipscore | -0.000 | [-0.003, +0.002] | -0.000 | [-0.006, +0.005] | Still no effect |
| GB - GR | greedy | bleu4_sentence | -0.004 | [-0.010, +0.003] | +0.013 | [-0.000, +0.027] | Still no effect |
| GB - GR | beam3 | meteor | -0.007 | [-0.012, -0.002] | +0.004 | [-0.007, +0.015] | New effect |
| GB - GR | beam3 | cider_d | -0.022 | [-0.039, -0.006] | +0.004 | [-0.031, +0.040] | New effect |
| GB - GR | beam3 | clipscore | +0.000 | [-0.002, +0.003] | +0.005 | [+0.000, +0.011] | Weakened |
| GB - GR | beam3 | bleu4_sentence | -0.006 | [-0.013, +0.000] | +0.002 | [-0.012, +0.014] | Still no effect |
| GB - BG | greedy | meteor | +0.012 | [+0.006, +0.017] | +0.019 | [+0.005, +0.033] | Held |
| GB - BG | greedy | cider_d | +0.026 | [+0.007, +0.046] | +0.074 | [+0.029, +0.118] | Held |
| GB - BG | greedy | clipscore | +0.010 | [+0.007, +0.013] | +0.012 | [+0.006, +0.018] | Held |
| GB - BG | greedy | bleu4_sentence | +0.010 | [+0.004, +0.017] | +0.020 | [+0.005, +0.035] | Held |
| GB - BG | beam3 | meteor | +0.008 | [+0.002, +0.014] | +0.013 | [+0.000, +0.026] | Held |
| GB - BG | beam3 | cider_d | +0.027 | [+0.005, +0.047] | +0.056 | [+0.016, +0.096] | Held |
| GB - BG | beam3 | clipscore | +0.010 | [+0.007, +0.013] | +0.012 | [+0.006, +0.018] | Held |
| GB - BG | beam3 | bleu4_sentence | +0.008 | [+0.000, +0.015] | +0.011 | [-0.004, +0.025] | New effect |
| GR4 - BG | greedy | meteor | -0.008 | [-0.014, -0.002] | -0.005 | [-0.018, +0.010] | New effect |
| GR4 - BG | greedy | cider_d | -0.045 | [-0.064, -0.025] | -0.032 | [-0.079, +0.015] | New effect |
| GR4 - BG | greedy | clipscore | -0.006 | [-0.009, -0.003] | -0.008 | [-0.015, -0.001] | Held |
| GR4 - BG | greedy | bleu4_sentence | -0.011 | [-0.017, -0.004] | -0.011 | [-0.029, +0.006] | New effect |
| GR4 - BG | beam3 | meteor | -0.004 | [-0.010, +0.002] | -0.014 | [-0.027, -0.001] | Weakened |
| GR4 - BG | beam3 | cider_d | -0.025 | [-0.046, -0.007] | -0.058 | [-0.102, -0.017] | Held |
| GR4 - BG | beam3 | clipscore | -0.005 | [-0.008, -0.002] | -0.008 | [-0.014, -0.002] | Held |
| GR4 - BG | beam3 | bleu4_sentence | -0.007 | [-0.014, -0.000] | -0.030 | [-0.048, -0.014] | Held |
| GR4 - GR | greedy | meteor | -0.019 | [-0.026, -0.013] | -0.015 | [-0.030, -0.002] | Held |
| GR4 - GR | greedy | cider_d | -0.092 | [-0.115, -0.070] | -0.077 | [-0.130, -0.027] | Held |
| GR4 - GR | greedy | clipscore | -0.017 | [-0.020, -0.014] | -0.020 | [-0.027, -0.013] | Held |
| GR4 - GR | greedy | bleu4_sentence | -0.025 | [-0.032, -0.017] | -0.018 | [-0.035, -0.002] | Held |
| GR4 - GR | beam3 | meteor | -0.020 | [-0.026, -0.013] | -0.024 | [-0.036, -0.010] | Held |
| GR4 - GR | beam3 | cider_d | -0.074 | [-0.095, -0.053] | -0.110 | [-0.161, -0.064] | Held |
| GR4 - GR | beam3 | clipscore | -0.015 | [-0.018, -0.012] | -0.015 | [-0.022, -0.008] | Held |
| GR4 - GR | beam3 | bleu4_sentence | -0.020 | [-0.028, -0.013] | -0.039 | [-0.057, -0.021] | Held |
| GR16 - GR | greedy | meteor | -0.007 | [-0.012, -0.002] | -0.009 | [-0.022, +0.004] | New effect |
| GR16 - GR | greedy | cider_d | -0.037 | [-0.053, -0.020] | -0.036 | [-0.082, +0.005] | New effect |
| GR16 - GR | greedy | clipscore | -0.006 | [-0.009, -0.004] | -0.009 | [-0.015, -0.003] | Held |
| GR16 - GR | greedy | bleu4_sentence | -0.011 | [-0.016, -0.004] | -0.008 | [-0.023, +0.006] | New effect |
| GR16 - GR | beam3 | meteor | -0.010 | [-0.014, -0.005] | -0.011 | [-0.021, -0.000] | Held |
| GR16 - GR | beam3 | cider_d | -0.037 | [-0.053, -0.022] | -0.048 | [-0.090, -0.010] | Held |
| GR16 - GR | beam3 | clipscore | -0.007 | [-0.009, -0.005] | -0.002 | [-0.007, +0.004] | New effect |
| GR16 - GR | beam3 | bleu4_sentence | -0.013 | [-0.020, -0.007] | -0.017 | [-0.031, -0.003] | Held |
| OC - GR | greedy | meteor | +0.002 | [-0.003, +0.007] | +0.003 | [-0.008, +0.014] | Still no effect |
| OC - GR | greedy | cider_d | -0.008 | [-0.024, +0.009] | -0.002 | [-0.043, +0.035] | Still no effect |
| OC - GR | greedy | clipscore | -0.000 | [-0.003, +0.002] | +0.002 | [-0.004, +0.006] | Still no effect |
| OC - GR | greedy | bleu4_sentence | -0.002 | [-0.008, +0.004] | +0.008 | [-0.007, +0.023] | Still no effect |
| OC - GR | beam3 | meteor | +0.001 | [-0.004, +0.006] | -0.003 | [-0.014, +0.008] | Still no effect |
| OC - GR | beam3 | cider_d | +0.002 | [-0.014, +0.019] | -0.030 | [-0.069, +0.010] | Still no effect |
| OC - GR | beam3 | clipscore | +0.001 | [-0.001, +0.004] | +0.007 | [+0.001, +0.012] | Weakened |
| OC - GR | beam3 | bleu4_sentence | -0.000 | [-0.007, +0.006] | -0.005 | [-0.019, +0.008] | Still no effect |
| OC - GR16 | greedy | meteor | +0.009 | [+0.004, +0.015] | +0.012 | [-0.000, +0.023] | New effect |
| OC - GR16 | greedy | cider_d | +0.029 | [+0.010, +0.047] | +0.033 | [-0.015, +0.081] | New effect |
| OC - GR16 | greedy | clipscore | +0.006 | [+0.003, +0.009] | +0.010 | [+0.004, +0.016] | Held |
| OC - GR16 | greedy | bleu4_sentence | +0.008 | [+0.002, +0.015] | +0.016 | [-0.001, +0.034] | New effect |
| OC - GR16 | beam3 | meteor | +0.010 | [+0.005, +0.015] | +0.007 | [-0.005, +0.020] | New effect |
| OC - GR16 | beam3 | cider_d | +0.039 | [+0.022, +0.058] | +0.018 | [-0.027, +0.062] | New effect |
| OC - GR16 | beam3 | clipscore | +0.008 | [+0.006, +0.011] | +0.008 | [+0.003, +0.013] | Held |
| OC - GR16 | beam3 | bleu4_sentence | +0.013 | [+0.007, +0.020] | +0.011 | [-0.004, +0.028] | New effect |
| OC - BG | greedy | meteor | +0.014 | [+0.008, +0.019] | +0.013 | [+0.001, +0.026] | Held |
| OC - BG | greedy | cider_d | +0.040 | [+0.020, +0.059] | +0.043 | [-0.000, +0.086] | New effect |
| OC - BG | greedy | clipscore | +0.010 | [+0.007, +0.013] | +0.014 | [+0.007, +0.020] | Held |
| OC - BG | greedy | bleu4_sentence | +0.012 | [+0.005, +0.018] | +0.015 | [-0.000, +0.031] | New effect |
| OC - BG | beam3 | meteor | +0.016 | [+0.010, +0.022] | +0.006 | [-0.006, +0.018] | New effect |
| OC - BG | beam3 | cider_d | +0.051 | [+0.032, +0.070] | +0.022 | [-0.020, +0.063] | New effect |
| OC - BG | beam3 | clipscore | +0.011 | [+0.008, +0.014] | +0.013 | [+0.008, +0.019] | Held |
| OC - BG | beam3 | bleu4_sentence | +0.013 | [+0.006, +0.020] | +0.004 | [-0.011, +0.018] | New effect |

OC claim rule: test interval -0.024 to +0.009; claim holds.
