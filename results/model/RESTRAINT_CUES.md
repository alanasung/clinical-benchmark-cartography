# Option-level restraint cues (post hoc)

Pre-registered in `notes/PREREG_RESTRAINT_CUES.md`. Restraint-like option: Ruler A's restraint rule fires on the option text.

## Q1. Can a reasoning-free rule pick the key on restraint-keyed items?

| benchmark | items | chance | restraint-option rule | longest option | median restraint-like options |
|---|---|---|---|---|---|
| medqa, restraint-keyed | 20 | 20.0% | 88.8% | 20.0% | 1 |
| medqa, other | 1253 | 20.0% | 19.2% | 21.0% | 0 |
| medxpertqa, restraint-keyed | 74 | 10.0% | 62.3% | 6.8% | 2 |
| medxpertqa, other | 2376 | 10.0% | 8.6% | 9.1% | 0 |

## Q2. Do restraint-like distractors pull models away from the key?

MedXpertQA items whose key is not restraint-like. Logistic regression with Ruler D task, organ system and log stem length.

| model | items with a restraint-like distractor | accuracy with / without | adjusted OR (95% CI) | p |
|---|---|---|---|---|
| haiku | 331 of 2376 | 45.9% / 39.1% | 1.31 [1.01, 1.70] | 0.039 |
| sonnet | 331 of 2376 | 58.9% / 54.9% | 1.29 [0.99, 1.67] | 0.055 |

Secondary: restraint-keyed odds ratio (Ruler A flag) before and after adding the number of restraint-like options to the adjusted regression.

- haiku: OR 2.09 without, 1.77 [1.00, 3.14] with the count of restraint-like options
- sonnet: OR 1.72 without, 1.69 [0.94, 3.05] with the count of restraint-like options
