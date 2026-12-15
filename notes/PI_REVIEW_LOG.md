# PI review log

## 2026-12-15

Checked: reran the full analysis from a clean clone (results reproduce byte for byte), tests pass, and read the README and preregistration against MedHELM (arXiv 2505.23802) and the Bedi et al. JAMA 2025 systematic review of LLM evaluations in health care.

Changed: the task-axis argument is now credited to that prior work, and the README says the pilot's contribution is the item-level view inside exam benchmarks. Added two post-hoc checks: task breadth with "unclassified" dropped (H1 ratio stays 1.04, MedMCQA breadth 2.5 to 2.3) and bootstrap intervals on the H5 kappas (system 0.59 to 0.63, task 0.50 to 0.56).

Still open: the gap items still key restraint in every item and need matched foils, which need Alana's review as clinical content. The 150-item hand validation of Ruler A is not done, so the H2 shares stay approximate. Two early commit subjects on main use wording that the framing rule avoids; fixing them would need a history rewrite, which only Alana can approve.

Next step: do the hand validation sheet on the restraint detector first, since H2 and the gap items both lean on it.
