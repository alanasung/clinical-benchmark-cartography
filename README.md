<div align="center">

# Clinical benchmark cartography

**Mapping what medical QA benchmarks actually ask a clinician to do**

</div>

## Overview

Medical benchmarks are usually described by topic, meaning which organ system an item covers. For deployment the more useful description is task: what the clinician is asked to do, including deciding *not* to act. This repository maps 6,723 items from four public medical QA benchmarks onto a clinical blueprint (organ system x task x population), checks the map with an LLM task labeller and expert labels, and asks whether the newest, hardest benchmark covers more of clinical work or the same slice at higher difficulty.

> **Do harder medical benchmarks measure more of medicine, or the same slice at higher difficulty?**

The five hypotheses were [pre-registered](PREREGISTRATION.md) in the first commit, before any metric was computed. Later checks are marked post-hoc.

## Motivation

| Question | What is measured |
|---|---|
| Is the harder benchmark broader? | Effective number of physician tasks (exp of entropy) in MedXpertQA vs MedQA, with bootstrap CIs |
| How often is restraint the right answer? | Share of items whose key is "watch and wait", "stop the drug" or "send to the ED now" |
| Do benchmarks share blind spots? | Correlation of system x task footprints, raw and after removing each benchmark's marginals |
| Can items be solved without reasoning? | Accuracy of a word-association solver against chance |
| Do models fail on a different slice? | Task mix and breadth of items Claude Haiku 5.5 and Sonnet 5.5 get wrong vs right |

## Pipeline

| Stage | Input | Output |
|---|---|---|
| 1. Load | Public mirrors of MedMCQA, MedQA, MedXpertQA, PubMedQA (`data/MANIFEST.json` checksums) | 6,723 items |
| 2. Ruler A | Regex blueprint after the USMLE content outline (`src/cartography/blueprint.py`) | System, task, population and restraint flag per item |
| 3. Ruler B | TF-IDF + NMF, 30 topics | Word-topic label per item |
| 4. Ruler D | Claude Haiku 5.5 reads item and key (`eval/llm_ruler.py`) | Second task label and restraint flag |
| 5. Coverage | Labels from stages 2-4 | Breadth, footprints, blind-spot statistics (`src/cartography/coverage.py`) |
| 6. Shortcut | MedMCQA-derived co-occurrence corpus | Association-solver accuracy per benchmark |
| 7. Models | Every MedQA and MedXpertQA item, one sample each | Accuracy by task, failed-vs-solved task mix |

## Results

| Hypothesis | Verdict | Key number |
|---|---|---|
| H1. Harder is not broader | Supported | Task breadth ratio MedXpertQA / MedQA 1.04 [0.97, 1.13] under Ruler A, 1.09 [1.04, 1.16] under Ruler D; both inside the ±20% band |
| H2. Restraint is rarely the answer | Mixed | Restraint keyed in 0.2% / 1.6% / 3.0% of MedMCQA / MedQA / MedXpertQA (Ruler D: 3.0% and 4.4%); judgment-call stems straddle the 3% threshold |
| H3. Blind spots are shared | Supported, but weak | Footprint correlation 0.59-0.82 falls to 0.10-0.25 once marginals are removed (post-hoc) |
| H4. Association beats chance | Supported | 27.5% [25.1, 30.0] on MedQA vs 20% chance; at chance on MedXpertQA |
| H5. Rulers mostly agree | Supported | Kappa vs MedXpertQA experts: Ruler A 0.61 (system), 0.53 (task); Ruler D 0.65 (task) |

| Model accuracy, every item | MedQA (1,273) | MedXpertQA (2,450) |
|---|---|---|
| Claude Haiku 5.5 | 92.0% [90.4, 93.4] | 40.6% [38.6, 42.5] |
| Claude Sonnet 5.5 | - | 55.8% [53.8, 57.8] |

Harder here means harder within much the same task mix. MedXpertQA is at most slightly broader by task than MedQA (inside the ±20% band under both rulers), and the 976 items both models fail have a task breadth of 5.64, against 5.46 for all of MedQA. Restraint is the keyed answer in at most about 4% of items, but restraint-keyed MedXpertQA items are *easier* for both models (Haiku +18 points [6.5, 28.8], Sonnet +12 [0.7, 21.9], post-hoc), and the gap holds after adjusting for task, organ system and stem length, though the Sonnet interval only just excludes no effect. The options carry a cue that could explain part of the gap: on those items the key is usually one of about two restraint-like options out of ten, so a rule that just picks a restraint-like option scores 62% against 10% chance, and counting restraint-like options in the adjustment brings Haiku's odds ratio to 1.77 [1.00, 3.14] and Sonnet's to 1.69 [0.94, 3.05] (post-hoc, [pre-registered](notes/PREREG_RESTRAINT_CUES.md)). Restraint-like distractors do not make other items harder (odds ratio 1.31 [1.01, 1.70] for Haiku, 1.29 [0.99, 1.67] for Sonnet), so there is no sign that models lean toward doing less in general. Whether a model uses the cue is less clear. A follow-up with an open model that records its choices ([pre-registered](notes/PREREG_OPTION_CHOICE.md), Qwen3-4B, no reasoning) found that with the stem hidden it gets 13.5% of restraint-keyed items right [7.5, 23.1], no better than other items, and that its wrong answers pick restraint-like options 1.22 times as often as an even spread would [0.95, 1.51], so neither cue use nor a lean is shown. That model is far weaker than the Claude models (17.5% on items with a restraint-like distractor), so this does not settle it for them. So the restraint gap is about how rarely benchmarks ask, not evidence that models fail when they do. It also means a test of restraint needs foils where acting is correct, or a model that simply prefers doing less will look good.

**Provenance:** `results/tables/` and `results/figures/` come from `scripts/run_analysis.py`; model outputs are per-item JSONL in `results/model/` and `results/llm_ruler/`, summarised in [`results/model/ANALYSIS.md`](results/model/ANALYSIS.md), [`results/model/RESTRAINT_CUES.md`](results/model/RESTRAINT_CUES.md) and [`results/model/OPTION_CHOICE.md`](results/model/OPTION_CHOICE.md). Checksums for every committed result file are in `results/SHA256SUMS`. Model runs cost about $11 in total.

```bash
pip install -r requirements.txt
python scripts/run_analysis.py     # about 30 s on a laptop, no API key
python scripts/analyze_models.py   # re-derives the model tables from the committed JSONL
python scripts/restraint_cues.py   # option-level restraint cue check, no API key
python scripts/option_choice.py report   # which options Qwen3-4B picks, from the committed JSONL
```

![Task footprint](results/figures/task_footprint.png)

## Data and models

| Source | Year | Items used | Notes |
|---|---|---|---|
| MedMCQA | 2022 | 2,000 sampled from train | Test keys are not public, so contamination is possible |
| MedQA-USMLE | 2020 | 1,273 (test) | US licensing vignettes |
| MedXpertQA, text | 2025 | 2,450 (all) | Specialty-board level, 10 options, has expert task labels |
| PubMedQA, PQA-L | 2019 | 1,000 (all) | Yes / no / maybe, format contrast only |
| Claude Haiku 5.5 | | All MedQA and MedXpertQA items; Ruler D labeller | One sample per item, Batches API |
| Claude Sonnet 5.5 | | All MedXpertQA items | One sample per item |
| Qwen3-4B-Instruct-2507 | | 705 MedXpertQA items (405 with the stem, all 705 without) | Most likely letter, no reasoning, CPU |

## Metrics

| Metric | Definition |
|---|---|
| Effective tasks / systems | exp(Shannon entropy) of the label distribution |
| Restraint share | Share of items whose keyed answer is watchful waiting, de-escalation, stopping a drug or urgent referral |
| Residual footprint correlation | Spearman correlation of system x task cell shares after dividing out each benchmark's own marginals |
| Association lift | Solver accuracy minus 1 / number of options |
| Ruler agreement | Cohen's kappa vs MedXpertQA expert labels; AMI between Rulers A and B |

Intervals are 1,000-resample bootstraps or Wilson intervals for proportions.

## Repository guide

| Path | Contents |
|---|---|
| `PREREGISTRATION.md` | Hypotheses, thresholds and later rule fixes, kept separate |
| `TECHNICAL.md` | Full results with caveats, the three follow-up observations, next steps, limitations |
| `src/cartography/` | Data loading, rulers, coverage metrics (including both reference papers' definitions), shortcut solver, SAE ruler |
| `scripts/` | Analysis, model analysis, restraint cue check, figures, gap-item checks, SAE runner |
| `eval/` | Model accuracy and Ruler D (need an API key; `--mock` tests the pipeline) |
| `items/` | 24 draft restraint and escalation items, unreviewed |
| `annotation/` | 150-item hand-validation sheet and scorer |
| `tests/` | Unit tests for the rulers and coverage definitions |

## Related work

| Work | Relation to this repo |
|---|---|
| [Bohacek et al., 2025](https://arxiv.org/abs/2512.20638), Competency Gaps | SAE-based benchmark coverage maps; the planned Ruler C reuses its coverage definitions |
| [Conceptual Blindspots, 2025](https://arxiv.org/abs/2506.19708) | Suppressed vs exaggerated regions; used to frame MedXpertQA's musculoskeletal over-representation |
| [Bedi et al., JAMA 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC11480901) | Review of 519 health-care LLM evaluations, 44.5% on knowledge questions; same argument at study level |
| [MedHELM, 2025](https://arxiv.org/abs/2505.23802) | Clinician-validated taxonomy of 121 tasks; this repo works at item level inside exam-style benchmarks |

## Status

Pilot complete with no-model rulers, an LLM ruler and full accuracy runs on two Claude models. Not done: the SAE ruler (Ruler C, code and tests only, needs a GPU), the 150-item hand validation of Ruler A, and clinician review of the draft restraint items, which also need matched foils where acting is the correct answer. Both accuracy runs come from one model family, with one sample per item, and the LLM labeller is not a clinician.
