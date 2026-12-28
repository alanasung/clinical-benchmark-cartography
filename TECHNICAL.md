# Technical notes

Full detail behind the [README](./README.md): background, design, every analysis and check, reproduction commands and limitations.

## 1. Background

Do harder medical benchmarks measure more of medicine, or the same slice at higher difficulty?

This is a pilot study and a research plan. The pilot asks the question with instruments that
need no model and no GPU, on 6,723 items from four public medical QA benchmarks. The plan
(below) is how I would answer it properly with model-internal (SAE) instruments, following the
Competency Gaps method ([Bohacek et al., 2025](https://arxiv.org/abs/2512.20638)) and the
suppressed/exaggerated blind-spot framing of
[Conceptual Blindspots](https://arxiv.org/abs/2506.19708), neither of which has been applied to
medical benchmarks.

The angle here: medical benchmarks are usually described by topic (which organ
system). What matters for deployment is task, meaning what the clinician is asked to *do*.
One task in particular is easy to miss: deciding *not* to act.

The task argument itself is not new. A systematic review of 519 LLM evaluation studies in health
care found 44.5% tested medical knowledge such as licensing-exam questions, and very few tested
tasks like prescribing or referrals ([Bedi et al., JAMA 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC11480901)),
and [MedHELM](https://arxiv.org/abs/2505.23802) builds a clinician-validated taxonomy of 121
tasks to evaluate against. Both work at the level of whole studies or datasets. What this pilot
adds is the item level: inside exam-style benchmarks that look broad by topic, how is the task
mix distributed, and how often is restraint the keyed answer.

Hypotheses were [pre-registered](./PREREGISTRATION.md) before any metric was computed (it is the
first commit). Fixes to the rules after the first run, and every robustness check added in
review, are listed there separately from the hypotheses.

## 2. What the pilot can and cannot say

Can: how the items of each benchmark distribute over an expert-defined clinical blueprint
and over a word-topic space, and whether a reasoning-free solver beats chance.

Cannot:
- what a *model* represents, which needs the SAE ruler and is not run yet;
- how hard any item is for models other than two Claude models (below);
- anything about ground-truth coverage of medicine. Every coverage claim here is relative to a
  ruler, and the rulers are imperfect (Ruler A agrees with MedXpertQA's expert labels at kappa
  0.61 for organ system and 0.53 for task).

## 3. Instruments

| Ruler | What it is | Status |
|---|---|---|
| A. Clinical blueprint | Organ system x physician task x population, after the USMLE content outline. Transparent regex rules (`src/cartography/blueprint.py`). | Run. Validated against MedXpertQA's expert labels. Hand validation sheet ready (`annotation/`). |
| B. Lexical topics | TF-IDF + NMF, 30 topics, fit on an equal-size pool from each benchmark | Run |
| D. LLM task labels | Claude Haiku 5.5 reads each item and its key and picks a task and whether the key is restraint (`eval/llm_ruler.py`). Added after the pilot. | Run on all 5,723 multiple-choice items. Agrees with MedXpertQA's experts better than Ruler A (kappa 0.65 vs 0.53). |
| C. SAE concepts | Gemma 2 2B + Gemma Scope, layer 20, length-normalised activation sums, Competency-Gaps coverage definitions (`coverage.competency_gap_coverage`, unit-tested) | Code only. Needs a GPU. |

## 4. Data

| | Year | Items | Style |
|---|---|---|---|
| MedMCQA | 2022 | 2,000 sampled from train (test keys are not public) | Indian PG entrance exams, 9-word median stem |
| MedQA-USMLE | 2020 | 1,273 (test) | US licensing vignettes, 114-word median stem |
| MedXpertQA, text | 2025 | 2,450 (all) | Specialty-board level, 10 options; built with difficulty filtering and option synthesis |
| PubMedQA, PQA-L | 2019 | 1,000 (all) | Yes / no / maybe over abstracts (format contrast) |

The data comes from public GitHub mirrors of the Hugging Face releases (checksums in
`data/MANIFEST.json`).

## 5. Pilot results

95% intervals come from 1,000 bootstrap resamples at n = 1,000, or are Wilson intervals for
proportions. Checks marked *post-hoc* were added in review and were not pre-registered.

| | Pre-registered verdict | What the evidence supports |
|---|---|---|
| H1. Harder is not broader | Supported | The effective number of tasks is 5.67 for MedXpertQA and 5.44 for MedQA. The ratio is 1.04 (95% CI 0.97 to 1.13), inside the ±20% band. Only 2.1% of MedXpertQA items sit in task cells that MedQA barely uses. *Caveat:* "harder" is taken from the MedXpertQA paper, not measured here, and the length-matched control is weak because the two benchmarks have similar stem lengths. Ruler A's label noise could inflate both breadths; against MedXpertQA's expert labels it does so by only 2%, but on 3 near-even categories that check has little room to show anything. |
| H2. Restraint is rarely the answer | Mixed | Restraint or escalation is the keyed answer in 0.2%, 1.6% and 3.0% of MedMCQA, MedQA and MedXpertQA items (CI for MedXpertQA: 2.4% to 3.8%). Judgment-call stems are 3.1% of MedXpertQA (CI 2.4% to 3.8%), which straddles my 3% threshold. The verdict is a threshold call, so the fairer summary is "rare, and higher in MedXpertQA than MedQA": +1.4 points (95% CI 0.4 to 2.4, p = 0.005, *post-hoc*). The benchmarks also differ in country and format, so this is not clean evidence of a trend over time. |
| H3. Blind spots are shared | Supported as specified, but weaker than it looks | The footprints correlate (Spearman 0.59 to 0.82). *Post-hoc:* once each benchmark's own system and task marginals are factored out, the correlation drops to 0.10 to 0.25. Most of the shared empty cells would be empty by chance given those marginals (probability 0.30 to 0.59). The shared blind spot is the task axis itself: every benchmark under-samples judgment, ethics and adverse-effect tasks. There is no evidence of extra shared gaps at the level of individual cells. |
| H4. Association beats chance | Supported | A solver that only scores word co-occurrence in a MedMCQA-derived corpus reaches 27.5% on MedQA (chance 20%, CI 25.1% to 30.0%). *Post-hoc:* plain stem-option word overlap scores 17%, so this is association, not answer options echoing the stem. Across MedQA task types the lift shows no detectable difference (diagnosis 28%, management 28%, recall 29%; chi-square p = 0.65, *post-hoc*), but each rate is only known to about ±5 points. On MedMCQA it is not flat (p = 0.02). It is at chance on MedXpertQA. That benchmark's construction (difficulty filtering, option synthesis) could remove this shortcut by design, so this is not evidence that it measures a different construct. MedMCQA's 48% is inflated by sharing a source with the corpus. |
| H5. Rulers mostly agree | Supported | Ruler A vs the experts: kappa 0.61 (system, 95% CI 0.59 to 0.63) and 0.53 (task, CI 0.50 to 0.56, *post-hoc* intervals). The task kappa sits at the edge of what I'd call usable. Ruler A vs Ruler B: AMI 0.17. |

![Task footprint](./results/figures/task_footprint.png)

Three observations I think are worth following up, each still tentative:

1. The narrowing is one specialty. MedXpertQA spans fewer effective organ systems than MedQA
   (difference CI -1.29 to -0.02, so barely different from zero). This is one of several post-hoc
   comparisons, and it would not survive any correction for multiplicity. It is 20% musculoskeletal
   against 7% for MedQA. If its musculoskeletal share is set to MedQA's, its breadth (11.3)
   matches MedQA's. This is a candidate *exaggerated* region in the blind-spot sense.
2. Topic breadth and task breadth disagree. By word topics, MedMCQA is the broadest
   benchmark (26.3 effective topics, and the broadest in all 5 refits of the topic model with
   other seeds). By task it is the narrowest (2.5; 79% recall; 2.3 if the 2.1% of items Ruler A
   can't classify are dropped rather than counted as a task). This is the
   reason I'd add a task axis to any coverage map, including an SAE one.
3. The restraint gap is the most clinically relevant gap. "Reassure and watch", "stop the
   drug" and "send to the ED now" are the correct answer in at most about 3% of items under
   Ruler A, and about 4% under the LLM ruler (section 7).

![Coverage maps](./results/figures/system_x_task_maps.png)
![Restraint gap](./results/figures/restraint_gap.png)
![Association shortcut](./results/figures/association_shortcut.png)

## 6. Model accuracy (live pilot)

`eval/run_model.py` was run on Claude Haiku 5.5 for a random 300 items of each multiple-choice benchmark and the 24 draft gap items, and on Claude Sonnet 5.5 for 150 MedXpertQA items. One sample per item, a short reasoning prompt ending in "Answer: <letter>", no unparsed answers. Per-item results are in `results/model/`. The script does not log tokens; the cost was an estimated $3.

| benchmark | Haiku 5.5 | Sonnet 5.5 |
|---|---|---|
| MedMCQA (train-split sample) | 92.3% (n = 300) | - |
| MedQA | 90.0% (n = 300) | - |
| MedXpertQA | 39.0% (n = 300) | 58.7% (n = 150) |
| draft gap items | 24/24 | - |

What this adds:

- MedQA and MedMCQA are close to saturated for a small current model; MedXpertQA is not. These are the inputs to the accuracy-matched difficulty control for H1, and they say the harder benchmark is the only one where coverage differences can show up in accuracy at all.
- On MedXpertQA, Haiku's accuracy is low in every task cell with enough items (diagnosis 0.49, n = 45; management 0.40, n = 60; investigation 0.38, n = 74; recall/mechanism 0.33, n = 90). With these n the cells are not distinguishable, so this is the "same slice at higher difficulty" reading so far, not evidence of a task-specific gap.
- Keyed-restraint items are too rare to score inside the benchmarks (5 in the MedQA sample, 9 in MedXpertQA). The draft gap items are all answered correctly, which is exactly what the warning above predicts: every key is a restraint or escalation answer, so a model that prefers "do less" scores perfectly. They need matched foils before they measure anything.
- MedMCQA comes from the train split, so its 92% may partly reflect contamination.

## 7. Every item, two models, and a second task ruler

Added after the pilot and not pre-registered. Haiku 5.5 answered every MedQA test item and every MedXpertQA item, Sonnet 5.5 every MedXpertQA item (same prompt as above, one sample each, Batches API, about $8). Ruler D, an LLM task labeller, was run on all multiple-choice items for $0.34. `python scripts/analyze_models.py` writes the full tables to [`results/model/ANALYSIS.md`](./results/model/ANALYSIS.md).

| | MedQA (1,273) | MedXpertQA (2,450) |
|---|---|---|
| Haiku 5.5 | 92.0% [90.4, 93.4] | 40.6% [38.6, 42.5] |
| Sonnet 5.5 | - | 55.8% [53.8, 57.8] |

What changed with the full runs:

1. Restraint-keyed items are easier, not harder. On MedXpertQA's 74 items whose key is restraint or escalation, Haiku scores 58% against 40% on the rest (+18 points, 95% CI +6.5 to +28.8) and Sonnet 68% against 55% (+12, CI +0.7 to +21.9). On the 59 items both task rulers call restraint-keyed the gap is about the same (Haiku 54% vs 40%, Sonnet 68% vs 55%). Most restraint-keyed items are management questions with long stems, so the gap could reflect item type rather than restraint. Adjusting for Ruler D's task label, organ system and log stem length leaves odds ratios near 2 (Haiku 2.09 [1.25, 3.49], Sonnet 1.72 [1.01, 2.92]). Ruler A's task label cannot be used for this, because it files restraint-keyed management items under clinical_judgment by construction. The Sonnet interval only just clears 1, and none of this was pre-registered. Part of it is a cue in the options (item 5). What the committed runs cannot show is which option each wrong answer chose, since they store only whether each answer was right; `eval/run_model.py` now also stores the chosen option, so a future run can check whether wrong answers lean toward restraint options. So the restraint gap is a gap in how often benchmarks ask, not evidence that models fail when they do ask. It also fits the warning about the draft gap items: if models lean toward "do less", restraint-keyed items flatter them, and only matched foils where acting is correct can tell knowing when to hold back from preferring to.
2. On MedXpertQA, task predicts correctness beyond organ system (likelihood-ratio test, Haiku p = 0.012, Sonnet p = 0.005), but the effect is small. Adverse-effect, evidence-appraisal and prognosis items are hardest (Haiku 18%, 29% and 26%, each on fewer than 70 items), diagnosis, investigation and management sit together around 42%. On MedQA, at 92%, task predicts nothing (p = 0.96), so the saturated benchmark cannot show a task-specific gap at all.
3. The items models fail are not a narrower slice. The task mix of failed and solved MedXpertQA items differs only slightly (Jensen-Shannon distance 0.007 for Haiku, 0.010 for Sonnet; detectable at this n, permutation p = 0.016 and 0.0005), and their task breadth is the same within its interval (Haiku 5.77 failed vs 5.54 solved). The 976 items both models fail have a task breadth of 5.64, against 5.46 for all of MedQA. This is the accuracy-based version of the difficulty control that the length match could not provide, and it agrees with H1: harder here means harder within much the same task mix.
4. H1 and H2 do not depend on the regex ruler. Ruler D agrees with the MedXpertQA experts at kappa 0.65 [0.63, 0.68], against 0.53 for Ruler A, and with Ruler A at 0.58 over 10 task classes. Under Ruler D the H1 ratio is 1.09 [1.04, 1.16], still inside the pre-registered ±20% band, though its interval now excludes 1, so MedXpertQA may be slightly broader by task. Restraint-keyed shares rise under Ruler D (MedQA 3.0%, MedXpertQA 4.4%) but stay well under the 10% refutation threshold. The two rulers agree on 59 MedXpertQA restraint items and disagree on 65, so which items count as restraint is still the shakiest label in the study.
5. The key on restraint-keyed items stands out among the options (pre-registered in [`notes/PREREG_RESTRAINT_CUES.md`](./notes/PREREG_RESTRAINT_CUES.md), still post-hoc relative to the main study; `python scripts/restraint_cues.py` writes [`results/model/RESTRAINT_CUES.md`](./results/model/RESTRAINT_CUES.md)). Applying Ruler A's restraint rule to every option, the 74 restraint-keyed MedXpertQA items have a median of 2 restraint-like options out of 10, and a rule that picks one of them at random scores 62% against 10% chance (MedQA: 89% on 20 items against 20%). On all other MedXpertQA items the same rule scores 9%, so it is no shortcut in general, only on the items where restraint is keyed. Adding the count of restraint-like options to the adjusted regression moves the restraint odds ratio from 2.09 to 1.77 [1.00, 3.14] for Haiku and from 1.72 to 1.69 [0.94, 3.05] for Sonnet, so neither interval clearly excludes 1 any more. By the pre-registered rule (at least 50%) this cue is enough to explain much of the gap, if models use it (item 6). The other direction does not show a lean toward doing less: on items whose key is not restraint-like, having a restraint-like distractor goes with slightly *higher* accuracy after the same adjustment (Haiku OR 1.31 [1.01, 1.70], Sonnet 1.29 [0.99, 1.67]), which for Haiku is evidence against such a lean and for Sonnet is inconclusive. The restraint rule on options has not been hand-validated, and the check says nothing about which options the Claude models actually chose.
6. An open model does not visibly use that cue, and shows no clear lean (pre-registered in [`notes/PREREG_OPTION_CHOICE.md`](./notes/PREREG_OPTION_CHOICE.md); [`results/model/OPTION_CHOICE.md`](./results/model/OPTION_CHOICE.md)). Qwen3-4B-Instruct-2507 answered with its most likely letter, no reasoning, and every choice is stored. With the stem hidden it gets 13.5% [7.5, 23.1] of the 74 restraint-keyed items, against 14.6% on the 631 others (difference -1.1 points [-7.8, +8.9]), so the regex cue is in the text but this model does not pick up on it. This is the kind of choices-only baseline used by [Balepur et al. (2024)](https://arxiv.org/abs/2402.12483). With the stem, 19.8% of its 273 wrong answers on items with only restraint-like distractors go to a restraint-like option, against 16.2% if wrong picks were spread evenly: a ratio of 1.22 [0.95, 1.51], and about the same with the stem hidden or after weighting by letter use. By the rule fixed in advance that is no lean shown, though the interval allows one of up to about 50%. The model is above chance but weak (17.5% [13.8, 22.0] on those items, 24.3% [16.0, 35.2] on restraint-keyed ones), so none of this explains the Claude gap directly. One prompt wording and one option order.

Limits: the accuracy runs use two models from one family, one sample per item, and an LLM labeller that is not a clinician; the expert labels only cover three coarse tasks, so the 10-class Ruler D labels are checked only at that coarse level.

## 8. Draft gap items

`items/gap_items_draft.jsonl` holds 24 draft items. Each targets the restraint or escalation
gap, and each has action-type distractors. Ruler A places 21 of 24 in the intended task cell.
Option length is now balanced: across the 24 items the key sits at each length rank (shortest to
longest) 4, 5, 6, 4 and 5 times, so no fixed-length rule beats 25%. Getting there took three
passes. The first draft keyed the longest option in 17 of 24; the fix overshot to the
second-longest in 11 of 24 (46% for that rule), which is why the check tests every rank.

A bigger problem remains: every key is a restraint or escalation answer, so a model that simply
prefers "do less" would score perfectly without knowing when restraint is right. The full set
needs matched foils, items with the same kind of stem where acting is correct and restraint is a
distractor. The items are unreviewed and are not a result. They show the item format I'd
validate in the gap-guided items step below.

## 9. Next steps

The scope is deliberately cuttable.

| Weeks | Goal | Concrete output | Decision point |
|---|---|---|---|
| 1-2 | Reproduce a Competency-Gaps coverage map for MedQA with Gemma 2 2B and Gemma Scope layer 20 (`scripts/run_sae_ruler.py`). Repeat the paper's robustness check (drop 20% of items, 100 runs). | Coverage map and missing / under / over feature lists | Does my pipeline match the reference implementation? If not, use the paper's reference implementation. |
| 3-5 | Longitudinal map over MedMCQA, MedQA and MedXpertQA. Replace the length control with a *difficulty-matched* control: fit an IRT model on several open models' responses, then compare coverage inside difficulty strata. Then repeat with a second SAE (Llama Scope on Llama 3.1 8B). | Coverage maps over generations, with agreement between Ruler A and the SAE ruler | Do the SAE ruler and the blueprint agree on the task-axis gap? If not, which one is wrong, checked by hand on disagreement items? |
| 6-8 | Gap-guided items. Clinician review of about 100 restraint, escalation and uncertainty items (the 24 drafts are a seed), each paired with a foil where acting is correct. Check they activate the predicted SAE region, then test whether models near ceiling on MedQA drop on them. | Released, validated item set | If models don't drop, the gap is in coverage, not competency. That is still a finding. |
| 9-10 | Write-up | Results section and an open tool (benchmark + model in, coverage map out) | — |

Open questions:
- What is the right *reference* distribution for blind spots? Options include a clinical
  guideline corpus, real case vignettes, or the union of benchmarks. The Conceptual Blindspots
  score needs paired samples, and benchmarks have none.
- How should "difficulty" be defined for the difficulty-matched control?
- Should a shared-blind-spot test across benchmarks use the residual-after-marginals statistic
  from H3 above?

## 10. Limitations

- Ruler A is a rule set, not a clinician. Its restraint detector was refined after a spot check,
  and some false positives remain (for example "Refer for a right adrenalectomy"). Treat the
  H2 shares as approximate until the 150-item hand validation in `annotation/` is done.
- MedMCQA is a train-split sample. The association solver's corpus comes from the same source,
  even after removing 4,029 near-duplicates.
- The only model runs are accuracy runs on two Claude models, one sample per item, the Ruler D labeller, and one open-model choice check. Nothing here measures what a model represents.

## 11. Run it

```bash
pip install -r requirements.txt
python scripts/run_analysis.py      # downloads data, writes results/ (about 30 s on a laptop)
python scripts/check_gap_items.py
pytest -q

# model runs (need ANTHROPIC_API_KEY and `pip install anthropic`; responses are cached in data/cache/)
python eval/run_model.py --benchmark medxpertqa --n 0 --model claude-sonnet-5-5
python eval/llm_ruler.py
python scripts/analyze_models.py
python scripts/restraint_cues.py     # no API key; reads the committed runs

# open-model choice check (pip install torch transformers; CPU, about an hour on 4 cores, no API key)
python scripts/option_choice.py run --model <Qwen3-4B-Instruct-2507 dir>
python scripts/option_choice.py report
```

The NMF topic numbers (Ruler B) can differ from the committed files in the last few digits on a
different BLAS build; every other result file reproduces byte for byte.

`src/cartography/`: data loading, rulers, coverage metrics (including both papers' definitions),
shortcut solver, SAE ruler · `scripts/`: analysis, figures, SAE runner · `items/`: draft gap items ·
`eval/`: model accuracy (needs an API key; `--mock` only tests the pipeline) · `annotation/`:
hand validation.
