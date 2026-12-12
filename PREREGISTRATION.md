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

(none yet)
