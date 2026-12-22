# Pre-registration: option-level restraint cues (post-hoc relative to the main study)

Written 2026-12-22, before the script below was run. This follows up the post-hoc finding that
restraint-keyed MedXpertQA items are easier for both models (Haiku +18 points, Sonnet +12). The
committed model runs store only right or wrong, so they cannot show which option a model chose.
Two questions can still be asked of the options themselves, on CPU and with no new model calls.

## Definitions

- A *restraint-like option* is an option for which Ruler A's `gold_is_restraint` would fire if
  that option were the key (same regexes, same drug-switch exclusion).
- *Restraint-option heuristic*: on an item with at least one restraint-like option, pick
  uniformly among the restraint-like options; otherwise pick uniformly among all options.
  Reported as expected accuracy (1 / number of restraint-like options when the key is one of
  them, else 0), so no random seed is involved.
- *Longest-option heuristic*: the existing `longest_option` rule, seed 0.

## Questions and decision rules

Q1. Can a reasoning-free rule pick the key on restraint-keyed items? On MedXpertQA's 74
restraint-keyed items (and MedQA's 20, reported but not interpreted), report the
restraint-option heuristic's expected accuracy and the longest-option accuracy, against chance.
- If the restraint-option heuristic scores at least 50% on restraint-keyed MedXpertQA items,
  I will say a "pick the do-less option" cue is enough to explain much of the 12-18 point gap.
- If it scores under 30%, I will say the keyed option is not singled out by its wording.
- In between, I will call it a partial cue.

Q2. Do restraint-like distractors pull models away from the key? On MedXpertQA items whose key is
*not* restraint-like, fit, for each model, the same logistic regression as the adjusted restraint
gap (`correct ~ has_restraint_distractor + C(Ruler D task) + C(system) + log(stem length)`).
- OR below 1 with a 95% CI excluding 1: consistent with models leaning toward "do less".
- CI including 1: no evidence either way at this n.
- OR above 1 with a CI excluding 1: evidence against a "do less" lean.

Secondary, descriptive only: add the number of restraint-like options to the existing adjusted
restraint-gap regression and report whether the restraint odds ratio moves.

All of this is post-hoc relative to `PREREGISTRATION.md`, uses a regex ruler that has not been
hand-validated, and cannot replace a run that stores the chosen option.
