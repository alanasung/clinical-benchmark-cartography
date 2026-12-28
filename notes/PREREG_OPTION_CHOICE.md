# Pre-registration: which options does a model pick on restraint items?

Written 2026-12-27, before any model saw these prompts. Only token counts and the group sizes
below were computed first. It follows `PREREG_RESTRAINT_CUES.md`, which could look at the options
but not at what a model chose, because the committed Claude runs store only right or wrong.

## Setup

- Model: Qwen3-4B-Instruct-2507 in fp32 on CPU. The answer is the most likely letter after
  "Answer:", with no reasoning. This is a much weaker reader of MedXpertQA than the Claude runs,
  so the result is about this model and does not explain the Claude gap directly.
- Items, all MedXpertQA, split by Ruler A's restraint rule applied to every option:
  - `restraint_key`: the key is restraint-like (74).
  - `restraint_distractor`: only distractors are restraint-like (331).
  - `neither`: no restraint-like option, 300 sampled with seed 0.
- Prompts: `full` (stem and options) on the first two groups, `options_only` (stem hidden) on all three.

## Questions and rules

Precondition for Q1: `full` accuracy on `restraint_distractor` has a Wilson lower bound above 10%.
If not, the model is guessing and Q1 is reported but not interpreted.

Q1. Does the model lean toward doing less when it is wrong? Take the wrong `full` answers on
`restraint_distractor`. If wrong picks were spread evenly over the nine distractors, the expected
share that is restraint-like is the mean of (restraint-like distractors / 9). Report observed over
expected with a 95% bootstrap over items (4,000 draws).
- Interval above 1: a lean toward restraint-like options.
- Interval below 1: a lean away from them.
- Interval includes 1: no lean shown.
Secondary: the same ratio with the expected share weighted by how often the model picks each
letter, in case restraint-like options sit at letters the model likes; and the ratio on `options_only`.

Q2. Do the options alone give away restraint keys? Compare `options_only` accuracy on
`restraint_key` with 10% chance and with the other two groups pooled.
- Wilson lower bound above 10% and a Newcombe interval on the difference above 0: the cue found
  with the regex rule is one a model can use.
- Otherwise: the regex cue is real in the text, but this model does not use it, and the README
  should not suggest that models do.

Limits known in advance: one model, one prompt wording, one option order, 74 restraint-keyed
items, and a restraint rule that nobody has hand-validated on options.
