# PI review log

## 2026-12-15

Checked: reran the full analysis from a clean clone (results reproduce byte for byte), tests pass, and read the README and preregistration against MedHELM (arXiv 2505.23802) and the Bedi et al. JAMA 2025 systematic review of LLM evaluations in health care.

Changed: the task-axis argument is now credited to that prior work, and the README says the pilot's contribution is the item-level view inside exam benchmarks. Added two post-hoc checks: task breadth with "unclassified" dropped (H1 ratio stays 1.04, MedMCQA breadth 2.5 to 2.3) and bootstrap intervals on the H5 kappas (system 0.59 to 0.63, task 0.50 to 0.56).

Still open: the gap items still key restraint in every item and need matched foils, which need Alana's review as clinical content. The 150-item hand validation of Ruler A is not done, so the H2 shares stay approximate. Two early commit subjects on main use wording that the framing rule avoids; fixing them would need a history rewrite, which only Alana can approve.

Next step: do the hand validation sheet on the restraint detector first, since H2 and the gap items both lean on it.

## 2026-12-20

Checked: reran both analysis scripts from a fresh clone (tables reproduce byte for byte), tests pass, and re-read the post-hoc claim that restraint-keyed MedXpertQA items are easier, against MedHELM and the Bedi et al. review. The worry was that restraint-keyed items are mostly management questions with longer stems, so the 12-18 point gap could be item type.

Changed: `analyze_models.py` now fits a logistic regression with Ruler D task, organ system and log stem length; the odds ratio stays near 2 (Haiku 2.09 [1.25, 3.49], Sonnet 1.72 [1.01, 2.92]). Ruler A task is deliberately not used, because it assigns clinical_judgment from the restraint flag. README and TECHNICAL say this, and that the Sonnet interval barely clears 1. `eval/run_model.py` now stores the chosen option, since the committed runs keep only right or wrong and so cannot test whether wrong answers lean toward restraint options.

Still open: the 150-item hand validation of Ruler A's restraint flag (needs Alana as annotator); matched foils for the gap items (needs Alana's review as clinical content); a cue in the keyed option's wording is not ruled out; one sample per item and one model family.

Next step: do the hand validation sheet; when credit allows a rerun, use the stored predictions to check whether errors lean toward restraint options.

## 2026-12-22

Checked: fresh venv, tests pass, `run_analysis.py`, `analyze_models.py` and `check_gap_items.py` rerun. Every table reproduces except Ruler B's NMF numbers, which drift in the last few digits on this BLAS build. Every number in README and TECHNICAL was checked against `results/`.

Changed: the README no longer says MedXpertQA is not broader by task, since Ruler D's ratio interval excludes 1. TECHNICAL now gives the restraint share under both rulers, lists evidence appraisal among the hardest MedXpertQA tasks, and names next-step stages by content. Added a pre-registered option-level cue check (`notes/PREREG_RESTRAINT_CUES.md`, `scripts/restraint_cues.py`): on restraint-keyed MedXpertQA items a pick-a-restraint-option rule scores 62% against 10% chance, and counting restraint-like options pulls both adjusted odds ratios to intervals that touch or include 1. Restraint-like distractors do not lower accuracy on other items.

Still open: the 150-item hand validation of Ruler A's restraint flag, now also used on options (needs Alana as annotator); matched foils for the gap items (needs Alana's review as clinical content); which options models actually choose.

Next step: the hand validation sheet; when credit allows a rerun, use the stored predictions to see where wrong answers go.

## 2026-12-27

Checked: `run_analysis.py` rerun from a fresh clone with no changes to the committed files, and the restraint-cue claim read against choices-only baselines (Balepur et al. 2024, arXiv 2402.12483, abstract only because arxiv.org is blocked here). The README said part of the restraint gap is in the options, but a cue in the text only matters if a model uses it, and the committed runs do not store choices.

Changed: a pre-registered run of Qwen3-4B that stores every choice, with and without the stem. With the stem hidden it is no better on restraint-keyed items than on others (-1.1 points [-7.8, +8.9]), and its wrong answers show no clear lean toward restraint-like options (ratio 1.22 [0.95, 1.51]). README and TECHNICAL now say the cue could explain part of the gap rather than that it does. Two tests added.

Still open: the model is weak (17.5% with the stem), so the question stays open for the Claude models; one prompt wording and one option order; the 150-item hand validation of Ruler A's restraint flag, which this check also relies on (needs Alana as annotator); matched foils for the gap items (needs Alana's review as clinical content).

Next step: the hand validation sheet. If a stronger open model is available, rerun the same script on it with two option orders.
