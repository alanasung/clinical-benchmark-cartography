# Full-benchmark model runs and a second task ruler (post hoc)

## Accuracy on every item

| model | benchmark | items | accuracy (95% Wilson) |
|---|---|---|---|
| haiku | medqa | 1273 | 92.0% [90.4, 93.4] |
| haiku | medxpertqa | 2450 | 40.6% [38.6, 42.5] |
| sonnet | medxpertqa | 2450 | 55.8% [53.8, 57.8] |

## MedXpertQA accuracy by Ruler A task

| task | items | Haiku 5.5 | Sonnet 5.5 |
|---|---|---|---|
| recall_mechanism | 771 | 38.8% [35.4, 42.3] | 53.8% [50.3, 57.3] |
| diagnosis | 278 | 42.4% [36.8, 48.3] | 65.5% [59.7, 70.8] |
| investigation | 503 | 42.1% [37.9, 46.5] | 54.7% [50.3, 59.0] |
| management | 608 | 42.3% [38.4, 46.2] | 56.4% [52.4, 60.3] |
| adverse_effects | 28 | 17.9% [7.9, 35.6] | 39.3% [23.6, 57.6] |
| prognosis_risk | 65 | 26.2% [17.0, 38.0] | 50.8% [38.9, 62.5] |
| prevention | 70 | 40.0% [29.3, 51.7] | 52.9% [41.3, 64.1] |
| evidence_appraisal | 28 | 28.6% [15.3, 47.1] | 35.7% [20.7, 54.2] |
| clinical_judgment | 75 | 53.3% [42.2, 64.2] | 62.7% [51.4, 72.7] |

Does task predict correctness once organ system is controlled for (logistic regression, likelihood-ratio test, tasks with 20+ items)?

- haiku: LR = 19.7, df = 8, p = 0.0115
- sonnet: LR = 22.2, df = 8, p = 0.0045
- haiku_medqa: LR = 1.4, df = 6, p = 0.964

## Restraint- or escalation-keyed items (Ruler A)

| model | benchmark | restraint-keyed | other items | difference (Newcombe 95% CI) |
|---|---|---|---|---|
| haiku | medqa | 90.0% [69.9, 97.2] (n = 20) | 92.0% [90.4, 93.4] | -2.0 [-22.2, +5.4] |
| haiku | medxpertqa | 58.1% [46.7, 68.7] (n = 74) | 40.0% [38.1, 42.0] | +18.1 [+6.5, +28.8] |
| sonnet | medxpertqa | 67.6% [56.3, 77.1] (n = 74) | 55.4% [53.4, 57.4] | +12.1 [+0.7, +21.9] |

haiku, MedXpertQA items both rulers call restraint-keyed: 54.2% correct (n = 59), against 39.9% on items neither does.

sonnet, MedXpertQA items both rulers call restraint-keyed: 67.8% correct (n = 59), against 55.2% on items neither does.

Adjusted for Ruler D task, organ system and log stem length (logistic regression), odds ratio for a correct answer on restraint-keyed MedXpertQA items:

- haiku: OR 2.09 [1.25, 3.49], p = 0.005
- sonnet: OR 1.72 [1.01, 2.92], p = 0.046

## Task breadth of solved vs failed MedXpertQA items

If MedXpertQA is the same slice at higher difficulty, the items a model fails should have the same task mix as the items it solves. Effective number of tasks (Ruler A), bootstrap 95% CI, and the Jensen-Shannon distance between the two task mixes with a permutation p-value (2,000 label shuffles).

| model | solved: breadth | failed: breadth | JS distance | p |
|---|---|---|---|---|
| haiku | 5.54 [5.22, 5.81] | 5.77 [5.50, 6.02] | 0.007 | 0.016 |
| sonnet | 5.65 [5.39, 5.89] | 5.68 [5.37, 5.96] | 0.010 | 0.0005 |

Items both models fail: 976 of 2450; their task breadth 5.64 [5.30, 5.93] against 5.46 [5.18, 5.70] for all of MedQA.

## Ruler D: an LLM task ruler (Haiku 5.5, one label per item)

Agreement with MedXpertQA's expert task labels (Diagnosis / Treatment / Basic Science), on items each ruler maps into those three:

| ruler | share mappable | kappa (95% CI) |
|---|---|---|
| Ruler A (regex) | 0.98 | 0.53 [0.50, 0.56] |
| Ruler D (LLM) | 0.97 | 0.65 [0.63, 0.68] |

Ruler A vs Ruler D on all 5723 multiple-choice items, 10 task classes: kappa 0.58.

H1 (pre-registered band 0.8 to 1.2 for the MedXpertQA / MedQA ratio of effective task counts) under each ruler:

| ruler | MedQA breadth | MedXpertQA breadth | ratio (95% CI) |
|---|---|---|---|
| A | 5.46 | 5.70 | 1.04 [0.99, 1.11] |
| D | 5.34 | 5.84 | 1.09 [1.04, 1.16] |

H2 (restraint or escalation as the keyed answer) under each ruler, share of items (95% Wilson):

| benchmark | Ruler A | Ruler D | both | A only | D only |
|---|---|---|---|---|---|
| medmcqa | 0.2% [0.1, 0.5] | 0.5% [0.3, 0.9] | 2 | 2 | 8 |
| medqa | 1.6% [1.0, 2.4] | 3.0% [2.2, 4.1] | 16 | 4 | 22 |
| medxpertqa | 3.0% [2.4, 3.8] | 4.4% [3.7, 5.3] | 59 | 15 | 50 |
