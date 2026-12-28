# Which options does an open model pick on restraint items?

Pre-registered in `notes/PREREG_OPTION_CHOICE.md`. Qwen3-4B-Instruct-2507, fp32, most likely letter after "Answer:", no reasoning. Chance is 10%.

| prompt | items | n | accuracy (95% Wilson) |
|---|---|---|---|
| full | restraint_key | 74 | 24.3% [16.0, 35.2] |
| full | restraint_distractor | 331 | 17.5% [13.8, 22.0] |
| options_only | restraint_key | 74 | 13.5% [7.5, 23.1] |
| options_only | restraint_distractor | 331 | 16.3% [12.7, 20.7] |
| options_only | neither | 300 | 12.7% [9.4, 16.9] |

## Q1. Do wrong answers lean toward restraint-like options?

Items whose only restraint-like options are distractors. Ratio of the observed to the expected share of wrong picks that are restraint-like; 1 means no lean.

| prompt | expected share | wrong answers | observed | expected | ratio (95% bootstrap) |
|---|---|---|---|---|---|
| full | even over distractors | 273 | 19.8% | 16.2% | 1.22 [0.95, 1.51] |
| full | weighted by letter use | 273 | 19.8% | 16.1% | 1.23 [0.96, 1.52] |
| options_only | even over distractors | 277 | 19.5% | 16.0% | 1.22 [0.94, 1.49] |
| options_only | weighted by letter use | 277 | 19.5% | 16.2% | 1.20 [0.93, 1.48] |

## Q2. Do the options alone give away restraint keys?

Options-only accuracy on restraint-keyed items minus the other two groups pooled: -1.1 points [-7.8, +8.9] (Newcombe 95%).
