# Pre-registration

Written and committed **before** any coverage metric or shortcut-solver score was computed.
The git history is the timestamp: this file is in the first commit, the analysis code and
results come after it. Any hypothesis changed later is marked as an amendment at the bottom
instead of being edited in place.

## Research question

When medical QA benchmarks get harder, do they measure *more of medicine*, or the same slice
of medicine at higher difficulty?

The sharper version, which is my own angle: medical benchmarks may look broad by **topic**
(every organ system appears) while being narrow by **task** (what the clinician is asked to
*do*). Topic breadth is what benchmark papers report. Task breadth is what decides whether a
model is safe to put near a patient.

## Benchmarks (one lineage plus one contrast)

| Benchmark | Year | Source exam / style | Role |
|---|---|---|---|
| MedMCQA | 2022 | Indian AIIMS / NEET-PG entrance exams, short recall stems | generation 1 (recall) |
| MedQA-USMLE | 2020 | US licensing exam vignettes, Step 1 and Step 2/3 | generation 2 (vignettes) |
| MedXpertQA (text) | 2025 | Specialty-board-level questions, 10 options, built to be harder | generation 3 (expert) |
| PubMedQA (PQA-L) | 2019 | Yes/no/maybe questions over research abstracts | contrast: different format |

## Three rulers

Coverage only means something relative to a coordinate system. A benchmark cannot be faulted
for missing a concept the ruler cannot see. So I measure with three rulers that fail in
different ways, and report where they agree.

- **Ruler A, clinical blueprint (model-free, expert-defined).** Three axes taken from how
  medicine is actually examined and practised: organ system (USMLE content outline), physician
  task (USMLE physician-task list plus ACGME competencies), and patient population. Built with
  transparent rules, validated against MedXpertQA's own expert labels and against my hand labels.
- **Ruler B, lexical concept space (model-free, data-driven).** TF-IDF + NMF topics fit on the
  pooled items. Sees what words co-occur, nothing about meaning.
- **Ruler C, SAE feature space (model-relative).** Gemma-2-2B residual stream encoded with a
  pretrained Gemma Scope SAE. This is the ruler from the SAE competency-gap line of work. Needs
  a GPU, so it is provided as code and run separately.

## Hypotheses and what would refute them

**H1. Harder is not broader.** MedXpertQA covers the same task footprint as MedQA, only
harder. Measured on Ruler A's task axis at equal sample size:
- *Supported* if MedXpertQA's effective number of tasks (exp of entropy) is within ±20% of
  MedQA's, and under 10% of MedXpertQA items fall in task cells holding under 1% of MedQA items.
- *Refuted* if MedXpertQA's effective number of tasks exceeds MedQA's by more than 20%.

**H2. The restraint gap.** A core clinical skill is knowing when *not* to act: reassurance,
watchful waiting, stopping a drug, referring or escalating, saying the evidence is not enough.
I predict benchmarks almost never make restraint the correct answer.
- *Supported* if, in every benchmark, under 5% of items have a gold answer that is a
  restraint action, and under 3% of item stems ask about disposition, escalation,
  deprescribing or communicating uncertainty.
- *Refuted* if any multiple-choice benchmark has 10% or more restraint-gold items.

**H3. Blind spots are shared.** Benchmarks built independently, in different countries and
years, under-cover the same cells.
- *Supported* if the Spearman correlation of per-cell (system x task) coverage between every
  pair of the three multiple-choice benchmarks is at least 0.5.
- *Refuted* if any pair is below 0.3.

**H4. Part of "clinical reasoning" is association.** A solver with no reasoning at all, which
picks the option whose words co-occur most with the stem's words in a textbook-like corpus,
beats chance.
- *Supported* if the association solver beats chance on MedQA and MedMCQA (one-sided binomial,
  p < 0.01), and its margin over chance is smaller on MedXpertQA than on MedQA.
- *Refuted* if it is at chance on MedQA.

**H5. The rulers mostly agree.** Ruler A's system labels agree with MedXpertQA's expert
body-system labels at Cohen's kappa of at least 0.5. Rulers A and B share some structure
(adjusted mutual information 0.1 to 0.5) but not all, and the items where they disagree are
reported as their own category rather than thrown away.

## Fixed analysis choices

- Seed 0 everywhere. Coverage metrics on 1,000 items per benchmark, resampled 1,000 times for
  95% intervals.
- Ruler A cells with "unclassified" task are reported, never dropped, and the unclassified rate
  is itself a result about the ruler.
- The association solver's corpus is MedMCQA train questions and explanations **excluding**
  every sampled MedMCQA item.
- Difficulty confound: newer benchmarks have longer stems. H1 is re-run on length-matched
  subsamples. Model-accuracy-matched control is in `eval/` and needs an API key.

## Amendments

Made after the first run, before writing up. Each one is a fix to Ruler A, not a change to a
hypothesis or threshold.

1. **Restraint detector, false positives.** A spot-check of the flagged keys found "Referred pain
   (Rovsing sign)" matching *refer*, and drug switches ("Discontinue methimazole, start
   propylthiouracil") counting as restraint. Both are excluded now. First-run restraint shares
   were 0.25% / 1.6% / 3.1% (MedMCQA / MedQA / MedXpertQA).
2. **Restraint detector, misses.** On the draft gap items, written as restraint answers, the
   first detector recognised only 10 of 24 keys ("No antibiotic treatment", "Hospital admission
   for sepsis evaluation" and others were missed). Phrases were added, so its recall on those
   items (21/24) is now in-sample and should not be quoted as a validation figure.
3. **Task rule for management lead-ins.** "Most appropriate next step in management" was always
   labelled *management*, even when the key was "Reassurance". Such items are now labelled from
   the key: *clinical judgment* for restraint or escalation, *investigation* for a test. This
   raised MedXpertQA's judgment-stem share from 1.4% to 3.1%, which moved H2 from "supported" to
   "mixed". I report the stricter result.
4. **Lead-in coverage.** Bare "management" and "course of action" were added to the management
   rule. On the first run, items like "What should be management:" were falling through to recall.

## Post-hoc checks added in review (not pre-registered)

These were added after the results existed. They qualify the verdicts above and don't replace
them.

- H1: a bootstrap CI for the ratio itself (0.97 to 1.13) and for the difference in organ-system
  breadth (-1.29 to -0.02). Plus a counterfactual: MedXpertQA's breadth with its
  musculoskeletal share set to MedQA's.
- H2: Wilson 95% intervals on every share.
- H3: Spearman correlation recomputed after excluding cells empty in all three benchmarks, and
  on observed/expected residuals under system x task independence (0.10 to 0.25). Also the
  Poisson probability that each "shared empty" cell would be empty given the marginals.
  **Conclusion: the pre-registered statistic mostly reflects shared marginals.** The cell-level
  claim is withdrawn. The task-level claim stands.
- H4: a stem-option word-overlap baseline (17% on MedQA, below chance), to rule out the options
  simply echoing the stem.

### Second review round (also post-hoc)

- H2: the rise in restraint-keyed items from MedQA to MedXpertQA is +1.4 points (Newcombe 95% CI
  0.4 to 2.4, p = 0.005). The three benchmarks also differ in country, format and construction,
  so "generation" is not the only thing that changes between them.
- H4: per-task Wilson intervals and a chi-square test of equal solver accuracy across tasks
  (tasks with at least 20 items). MedQA p = 0.65 and MedXpertQA p = 0.96, but MedQA's per-task
  intervals are about ±5 points wide, so differences of that size are not ruled out. MedMCQA is
  not flat (p = 0.02).
- H1 label noise: on MedXpertQA's mappable items, Ruler A's task labels give an effective number
  of 3.00 against 2.93 from the expert labels (2% higher). Both sit near the maximum of 3, so
  this is a weak check; MedQA has no expert labels, so the ratio's exposure to label noise
  can't be measured here.
- Ruler B: NMF refit on 5 other pools and seeds. Effective topics move by about 1 (MedMCQA 25.4
  to 26.4) and MedMCQA is the broadest benchmark in every refit. Pooled AMI with Ruler A
  systems is 0.14 to 0.17.
- Gap items: the key's length rank among the 5 options is far from uniform (counts 3, 4, 6, 11,
  0 from shortest to longest; chi-square p = 0.008). "Pick the second-longest option" scores 46%
  against 20% chance. Removing the longest-option cue overshot into a new one. Rebalancing 7
  items' option wording (no change to which option is keyed) brings the counts to 4, 5, 6, 4, 5.

### Third review round (also post-hoc)

- H1 and task breadth with "unclassified" dropped instead of counted as a task: the ratio stays
  1.04, and MedMCQA's task breadth falls from 2.5 to 2.3. Neither verdict depends on it.
- H5: bootstrap 95% intervals on the kappas. System 0.59 to 0.63, clear of the 0.5 threshold.
  Task (not part of the threshold) 0.50 to 0.56.
