"""End-to-end analysis for H1-H5. Model-free: runs on a laptop CPU in a few minutes.

    python scripts/run_analysis.py

Writes results/summary.json, results/tables/*.csv and results/figures/*.png.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import adjusted_mutual_info_score, cohen_kappa_score

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from cartography import blueprint as bp  # noqa: E402
from cartography import coverage as cv  # noqa: E402
from cartography import data  # noqa: E402
from cartography.lexical import LexicalRuler  # noqa: E402
from cartography.shortcut import AssociationSolver, corpus_docs, dedupe, longest_option  # noqa: E402

SEED = 0
N_EQ = 1000          # equal sample size for coverage metrics
N_BOOT = 1000
MC = ["medmcqa", "medqa", "medxpertqa"]
ALL = MC + ["pubmedqa"]
NAMES = {"medmcqa": "MedMCQA (2022)", "medqa": "MedQA-USMLE (2020)",
         "medxpertqa": "MedXpertQA (2025)", "pubmedqa": "PubMedQA (2019)"}
TASKS = [t for t in bp.TASKS]
CLINICAL_TASKS = [t for t in TASKS if t not in ("unclassified",)]
OUT = "results"


def main():
    os.makedirs(f"{OUT}/tables", exist_ok=True)
    os.makedirs(f"{OUT}/figures", exist_ok=True)
    data.fetch()
    items, corpus_rows = data.load_all(SEED)
    texts = [data.item_text(it) for it in items]
    rng = np.random.default_rng(SEED)
    S: dict = {"n_items": {b: sum(it["benchmark"] == b for it in items) for b in ALL}}

    # Ruler A
    lab = pd.DataFrame([bp.label(it, t) for it, t in zip(items, texts)])
    lab["id"] = [it["id"] for it in items]
    lab["benchmark"] = [it["benchmark"] for it in items]
    lab["stem_len"] = [len(it["stem"].split()) for it in items]
    lab["cell"] = lab.system + "|" + lab.task

    # Validation against MedXpertQA expert labels (H5, first half)
    mx = lab.benchmark == "medxpertqa"
    meta = [it["meta"] for it in items if it["benchmark"] == "medxpertqa"]
    exp_sys = pd.Series([bp.MXQA_SYSTEM_MAP[m["expert_system"]] for m in meta])
    our_sys = lab[mx].system.map(lambda s: bp.RULER_TO_MXQA_SYSTEM.get(s, s)).reset_index(drop=True)
    exp_task = pd.Series([bp.MXQA_TASK_MAP[m["expert_task"]] for m in meta])
    our_task = lab[mx].task.map(lambda t: bp.RULER_TO_MXQA_TASK.get(t, t)).reset_index(drop=True)
    tmask = our_task.isin(["diagnosis", "management", "recall_mechanism"])
    S["validation_vs_medxpertqa_experts"] = {
        "system_kappa": cohen_kappa_score(exp_sys, our_sys),
        "system_agreement": float((exp_sys == our_sys).mean()),
        "task_kappa_on_mappable": cohen_kappa_score(exp_task[tmask], our_task[tmask]),
        "task_agreement_on_mappable": float((exp_task[tmask] == our_task[tmask]).mean()),
        "task_mappable_share": float(tmask.mean()),
        "medxpertqa_own_task_taxonomy": sorted(set(m["expert_task"] for m in meta)),
    }
    pd.crosstab(exp_sys, our_sys).to_csv(f"{OUT}/tables/validation_system_confusion.csv")
    pd.crosstab(exp_task, our_task).to_csv(f"{OUT}/tables/validation_task_confusion.csv")

    # Ruler B
    pool_idx = np.concatenate([rng.choice(np.flatnonzero(lab.benchmark == b), N_EQ, replace=False) for b in ALL])
    lex = LexicalRuler(n_topics=30, seed=SEED).fit([texts[i] for i in pool_idx])
    L = lex.transform(texts)
    lab["lex_topic"] = L.argmax(1)
    names = lex.topic_names()
    pd.DataFrame({"topic": range(len(names)), "top_words": names}).to_csv(f"{OUT}/tables/lexical_topics.csv", index=False)

    # Coverage metrics, all rulers
    cells = [f"{s}|{t}" for s in bp.SYSTEMS for t in TASKS]
    rulers = {
        "task": (lambda d: cv.one_hot(d.task.tolist(), TASKS)),
        "system": (lambda d: cv.one_hot(d.system.tolist(), bp.SYSTEMS)),
        "system_x_task": (lambda d: cv.one_hot(d.cell.tolist(), cells)),
        "population": (lambda d: cv.one_hot(d.population.tolist(), bp.POPULATIONS)),
        "lexical_nmf": (lambda d: L[d.index.values]),
    }
    rows, profiles = [], {}
    for rname, fn in rulers.items():
        for b in ALL:
            M = fn(lab[lab.benchmark == b])
            p = cv.profile(M)
            profiles[(rname, b)] = p
            eff = cv.bootstrap(M, cv.effective_number, N_BOOT, N_EQ, SEED)
            rows.append(dict(ruler=rname, benchmark=b, eff_number=eff[0], eff_lo=eff[1], eff_hi=eff[2],
                             top3_share=cv.top_share(p), gini=cv.gini(p),
                             concepts_ge_1pct=cv.cells_covered(p), n_concepts=len(p)))
    cov = pd.DataFrame(rows)
    cov.to_csv(f"{OUT}/tables/coverage_metrics.csv", index=False)

    shares = {}
    for axis, vocab in [("task", TASKS), ("system", bp.SYSTEMS), ("population", bp.POPULATIONS)]:
        t = pd.crosstab(lab[axis], lab.benchmark, normalize="columns").reindex(vocab).fillna(0)[ALL]
        t.round(4).to_csv(f"{OUT}/tables/share_by_{axis}.csv")
        shares[axis] = t

    # H1: harder is not broader
    def eff_tasks(d):
        return cv.bootstrap(cv.one_hot(d.task.tolist(), TASKS), cv.effective_number, N_BOOT, N_EQ, SEED)

    mq, mxq = lab[lab.benchmark == "medqa"], lab[lab.benchmark == "medxpertqa"]
    p_mq, p_mx = profiles[("task", "medqa")], profiles[("task", "medxpertqa")]
    # length-matched control: resample MedXpertQA to MedQA's stem-length deciles
    bins = np.quantile(mq.stem_len, np.linspace(0, 1, 11))
    mq_bin = np.clip(np.digitize(mq.stem_len, bins[1:-1]), 0, 9)
    mx_bin = np.clip(np.digitize(mxq.stem_len, bins[1:-1]), 0, 9)
    target = np.bincount(mq_bin, minlength=10) / len(mq)
    pick = []
    for k in range(10):
        pool = mxq.index[mx_bin == k]
        if len(pool):
            pick += list(rng.choice(pool, int(round(target[k] * N_EQ)), replace=True))
    mx_matched = lab.loc[pick]
    e_mq, e_mx, e_mxm = eff_tasks(mq), eff_tasks(mxq), eff_tasks(mx_matched)
    p_mxm = cv.profile(cv.one_hot(mx_matched.task.tolist(), TASKS))
    S["H1"] = {
        "eff_tasks_medqa": e_mq, "eff_tasks_medxpertqa": e_mx, "eff_tasks_medxpertqa_length_matched": e_mxm,
        "ratio_medxpertqa_over_medqa": e_mx[0] / e_mq[0],
        "ratio_length_matched": e_mxm[0] / e_mq[0],
        "novel_task_mass_medxpertqa_vs_medqa": cv.novel_mass(p_mx, p_mq),
        "novel_task_mass_length_matched": cv.novel_mass(p_mxm, p_mq),
        "jsd_task": cv.jsd(p_mx, p_mq),
        "jsd_system": cv.jsd(profiles[("system", "medxpertqa")], profiles[("system", "medqa")]),
        "jsd_lexical": cv.jsd(profiles[("lexical_nmf", "medxpertqa")], profiles[("lexical_nmf", "medqa")]),
        "eff_systems_medqa": cov.query("ruler=='system' and benchmark=='medqa'").eff_number.item(),
        "eff_systems_medxpertqa": cov.query("ruler=='system' and benchmark=='medxpertqa'").eff_number.item(),
        "median_stem_words": lab.groupby("benchmark").stem_len.median().to_dict(),
    }
    r = S["H1"]["ratio_medxpertqa_over_medqa"]
    S["H1"]["verdict"] = ("supported" if 0.8 <= r <= 1.2 and S["H1"]["novel_task_mass_medxpertqa_vs_medqa"] < 0.10
                          else "refuted" if r > 1.2 else "mixed")

    # H2: the restraint gap
    rest = lab.groupby("benchmark").restraint_gold.mean()
    judg = lab.assign(j=lab.task == "clinical_judgment").groupby("benchmark").j.mean()
    S["H2"] = {"restraint_gold_share": rest.to_dict(), "judgment_stem_share": judg.to_dict(),
               "restraint_gold_count": lab.groupby("benchmark").restraint_gold.sum().astype(int).to_dict()}
    mc_ok = all(rest[b] < 0.05 and judg[b] < 0.03 for b in MC)
    mc_bad = any(rest[b] >= 0.10 for b in MC)
    S["H2"]["verdict"] = "supported" if mc_ok else "refuted" if mc_bad else "mixed"
    lab[lab.restraint_gold].merge(
        pd.DataFrame({"id": [it["id"] for it in items], "answer": [it["answer_text"] for it in items],
                      "lead_in": [bp.lead_in(it["stem"]) for it in items]}), on="id"
    )[["id", "benchmark", "task", "lead_in", "answer"]].to_csv(f"{OUT}/tables/restraint_gold_items.csv", index=False)

    # H3: shared blind spots
    rho = {}
    for i, a in enumerate(MC):
        for b in MC[i + 1:]:
            rho[f"{a}~{b}"] = cv.footprint_spearman(profiles[("system_x_task", a)], profiles[("system_x_task", b)])
    task_rho = {f"{a}~{b}": cv.footprint_spearman(profiles[("task", a)], profiles[("task", b)])
                for i, a in enumerate(MC) for b in MC[i + 1:]}
    shared_low = [c for k, c in enumerate(cells)
                  if c.split("|")[1] in ("management", "clinical_judgment", "prevention", "adverse_effects",
                                         "ethics_communication", "diagnosis")
                  and c.split("|")[0] != "general_multisystem"
                  and all(profiles[("system_x_task", b)][k] < 0.002 for b in MC)]
    S["H3"] = {"spearman_system_x_task": rho, "spearman_task": task_rho,
               "shared_empty_clinical_cells": shared_low, "n_shared_empty_clinical_cells": len(shared_low)}
    S["H3"]["verdict"] = ("supported" if min(rho.values()) >= 0.5 else
                          "refuted" if min(rho.values()) < 0.3 else "mixed")
    pd.DataFrame({b: profiles[("system_x_task", b)] for b in MC}, index=cells).round(4).to_csv(
        f"{OUT}/tables/system_x_task_footprints.csv")

    # H4: association shortcut
    eval_texts = [it["stem"] for it in items if it["benchmark"] in MC]
    docs, removed = dedupe(corpus_docs(corpus_rows), eval_texts)
    solver = AssociationSolver(docs)
    h4, per_item = {}, []
    for b in MC:
        sub = [it for it in items if it["benchmark"] == b]
        hits = np.array([solver.predict(it["stem"], it["options"], rng) == it["answer_idx"] for it in sub])
        lhits = np.array([longest_option(it["options"], rng) == it["answer_idx"] for it in sub])
        chance = float(np.mean([1 / len(it["options"]) for it in sub]))
        h4[b] = {"n": len(sub), "chance": chance, "association_acc": float(hits.mean()),
                 "association_margin_over_chance": float(hits.mean() - chance),
                 "association_relative_lift": float(hits.mean() / chance),
                 "p_value": binomtest(int(hits.sum()), len(sub), chance, alternative="greater").pvalue,
                 "longest_option_acc": float(lhits.mean())}
        for it, h in zip(sub, hits):
            per_item.append({"id": it["id"], "assoc_correct": bool(h)})
    pi = pd.DataFrame(per_item).merge(lab[["id", "benchmark", "task"]], on="id")
    by_task = pi.groupby(["benchmark", "task"]).assoc_correct.agg(["mean", "count"]).reset_index()
    by_task.to_csv(f"{OUT}/tables/association_by_task.csv", index=False)
    S["H4"] = {"corpus_docs": len(docs), "near_duplicates_removed": removed, "results": h4}
    ok = (h4["medqa"]["p_value"] < 0.01 and h4["medmcqa"]["p_value"] < 0.01 and
          h4["medxpertqa"]["association_relative_lift"] < h4["medqa"]["association_relative_lift"])
    S["H4"]["verdict"] = "supported" if ok else "refuted" if h4["medqa"]["p_value"] >= 0.01 else "mixed"

    # H5: rulers agree, mostly
    ami = {b: adjusted_mutual_info_score(lab[lab.benchmark == b].system, lab[lab.benchmark == b].lex_topic) for b in ALL}
    ami["pooled"] = adjusted_mutual_info_score(lab.system, lab.lex_topic)
    # disagreement category: item's Ruler A system differs from its lexical topic's majority system
    topic_major = lab.groupby("lex_topic").system.agg(lambda s: s.value_counts().index[0])
    lab["rulers_disagree"] = lab.system != lab.lex_topic.map(topic_major)
    S["H5"] = {"system_kappa_vs_experts": S["validation_vs_medxpertqa_experts"]["system_kappa"],
               "ami_ruleA_system_vs_ruleB_topic": ami,
               "disagreement_share": lab.groupby("benchmark").rulers_disagree.mean().to_dict()}
    k = S["H5"]["system_kappa_vs_experts"]
    S["H5"]["verdict"] = "supported" if k >= 0.5 and 0.1 <= ami["pooled"] <= 0.5 else "mixed" if k >= 0.4 else "refuted"

    # Robustness checks (added in review, NOT pre-registered)
    R = {}
    # H1: interval for the ratio itself, not just for each benchmark separately
    boot = np.random.default_rng(SEED + 1)
    Mq = cv.one_hot(mq.task.tolist(), TASKS)
    Mx = cv.one_hot(mxq.task.tolist(), TASKS)
    ratios = [cv.effective_number(cv.profile(Mx[boot.integers(0, len(Mx), N_EQ)])) /
              cv.effective_number(cv.profile(Mq[boot.integers(0, len(Mq), N_EQ)])) for _ in range(N_BOOT)]
    R["H1_ratio_95ci"] = [float(np.percentile(ratios, 2.5)), float(np.percentile(ratios, 97.5))]
    Sq = cv.one_hot(mq.system.tolist(), bp.SYSTEMS)
    Sx = cv.one_hot(mxq.system.tolist(), bp.SYSTEMS)
    diffs = [cv.effective_number(cv.profile(Sx[boot.integers(0, len(Sx), N_EQ)])) -
             cv.effective_number(cv.profile(Sq[boot.integers(0, len(Sq), N_EQ)])) for _ in range(N_BOOT)]
    R["system_breadth_diff_medxpertqa_minus_medqa_95ci"] = [float(np.percentile(diffs, 2.5)),
                                                             float(np.percentile(diffs, 97.5))]
    R["system_breadth_diff_share_below_zero"] = float(np.mean(np.array(diffs) < 0))
    # musculoskeletal share without the MSK excess: recompute MedXpertQA system breadth with MSK
    # down-weighted to MedQA's share, to check that MSK alone drives the narrowing
    p_sys_mx = profiles[("system", "medxpertqa")].copy()
    msk = bp.SYSTEMS.index("musculoskeletal")
    p_sys_mx[msk] = profiles[("system", "medqa")][msk]
    R["medxpertqa_system_breadth_if_msk_matched_medqa"] = cv.effective_number(p_sys_mx / p_sys_mx.sum())

    # H2: Wilson 95% intervals on the restraint shares
    from statsmodels.stats.proportion import proportion_confint  # noqa: E402
    R["H2_restraint_95ci"] = {}
    R["H2_judgment_95ci"] = {}
    for b in ALL:
        d = lab[lab.benchmark == b]
        R["H2_restraint_95ci"][b] = [float(x) for x in proportion_confint(int(d.restraint_gold.sum()), len(d), method="wilson")]
        R["H2_judgment_95ci"][b] = [float(x) for x in proportion_confint(int((d.task == "clinical_judgment").sum()), len(d), method="wilson")]

    # H3: is the agreement more than shared marginals and shared structural zeros?
    nz = np.array([any(profiles[("system_x_task", b)][k] > 0 for b in MC) for k in range(len(cells))])
    rho_nz, rho_resid = {}, {}
    resid = {}
    for b in MC:
        P = profiles[("system_x_task", b)].reshape(len(bp.SYSTEMS), len(TASKS))
        E = np.outer(P.sum(1), P.sum(0))                      # independence: system x task marginals
        resid[b] = ((P + 1e-4) / (E + 1e-4)).ravel()          # observed / expected
    for i, a in enumerate(MC):
        for b in MC[i + 1:]:
            rho_nz[f"{a}~{b}"] = cv.footprint_spearman(profiles[("system_x_task", a)][nz], profiles[("system_x_task", b)][nz])
            rho_resid[f"{a}~{b}"] = cv.footprint_spearman(np.log(resid[a][nz]), np.log(resid[b][nz]))
    R["H3_spearman_excluding_cells_empty_everywhere"] = rho_nz
    R["H3_spearman_of_residuals_vs_independence"] = rho_resid
    # how many of the "shared empty" cells would be expected to be empty from marginals alone
    exp_empty = {}
    for b in MC:
        P = profiles[("system_x_task", b)].reshape(len(bp.SYSTEMS), len(TASKS))
        n = int((lab.benchmark == b).sum())
        E = np.outer(P.sum(1), P.sum(0)).ravel()
        exp_empty[b] = float(np.mean([np.exp(-n * E[cells.index(c)]) for c in shared_low]))  # Poisson P(0)
    R["H3_mean_prob_shared_empty_cells_are_empty_under_independence"] = exp_empty

    # H4: is it association, or just the option repeating words from the stem?
    an = solver.analyze
    ov = {}
    for b in MC:
        sub = [it for it in items if it["benchmark"] == b]
        hits = []
        for it in sub:
            st = set(an(it["stem"]))
            sc = np.array([len(st & set(an(o))) / max(len(set(an(o))), 1) for o in it["options"]])
            best = np.flatnonzero(sc == sc.max())
            hits.append(int(rng.choice(best)) == it["answer_idx"])
        ov[b] = float(np.mean(hits))
    R["H4_stem_option_word_overlap_acc"] = ov
    R["H4_association_ci95"] = {b: [float(x) for x in proportion_confint(
        int(round(h4[b]["association_acc"] * h4[b]["n"])), h4[b]["n"], method="wilson")] for b in MC}
    # H2: is "rising across generations" more than noise? MedXpertQA vs MedQA, two proportions
    from statsmodels.stats.proportion import confint_proportions_2indep, test_proportions_2indep  # noqa: E402
    cq, nq = int(mq.restraint_gold.sum()), len(mq)
    cx, nx = int(mxq.restraint_gold.sum()), len(mxq)
    R["H2_restraint_diff_medxpertqa_minus_medqa"] = {
        "diff": cx / nx - cq / nq,
        "ci95_newcombe": [float(x) for x in confint_proportions_2indep(cx, nx, cq, nq, method="newcomb")],
        "p_value": float(test_proportions_2indep(cx, nx, cq, nq).pvalue),
    }

    # H4: "flat across task types" is a null claim, so give it a test and intervals
    from scipy.stats import chi2_contingency  # noqa: E402
    by_task = by_task.assign(n_correct=lambda d: (d["mean"] * d["count"]).round().astype(int))
    ci = [proportion_confint(k, n, method="wilson") for k, n in zip(by_task.n_correct, by_task["count"])]
    by_task["ci_lo"], by_task["ci_hi"] = [c[0] for c in ci], [c[1] for c in ci]
    by_task.drop(columns="n_correct").to_csv(f"{OUT}/tables/association_by_task.csv", index=False)
    R["H4_homogeneity_across_tasks_chi2_p"] = {}
    for b in MC:
        d = by_task[(by_task.benchmark == b) & (by_task["count"] >= 20) & (by_task.task != "unclassified")]
        tab = np.stack([d.n_correct, d["count"] - d.n_correct], 1)
        R["H4_homogeneity_across_tasks_chi2_p"][b] = float(chi2_contingency(tab)[1])

    # H1 rests on Ruler A's task labels (kappa 0.53). Label noise spreads items across
    # categories and so inflates breadth. MedXpertQA's expert labels show how much, on
    # the 3 categories both share; MedQA has no expert labels, so the ratio itself
    # can't be checked this way.
    cats3 = ["diagnosis", "management", "recall_mechanism"]
    e_exp = cv.effective_number(cv.profile(cv.one_hot(exp_task[tmask].tolist(), cats3)))
    e_our = cv.effective_number(cv.profile(cv.one_hot(our_task[tmask].tolist(), cats3)))
    R["H1_breadth_3cat_medxpertqa"] = {"expert_labels": e_exp, "ruler_a": e_our, "ruler_over_expert": e_our / e_exp}

    # "unclassified" is a ruler failure, not a task, but the pre-registered breadth counts it as
    # one. Check that H1 and the task-breadth ranking don't lean on it.
    def eff_clinical(d):
        d = d[d.task != "unclassified"]
        return cv.bootstrap(cv.one_hot(d.task.tolist(), CLINICAL_TASKS), cv.effective_number, N_BOOT, N_EQ, SEED)

    ec = {b: eff_clinical(lab[lab.benchmark == b]) for b in MC}
    R["task_breadth_excluding_unclassified"] = ec
    R["H1_ratio_excluding_unclassified"] = ec["medxpertqa"][0] / ec["medqa"][0]

    # H5 compares point kappas with a 0.5 threshold; give them intervals
    kb = np.random.default_rng(SEED + 2)
    ks, kt = [], []
    tm = tmask.values
    for _ in range(N_BOOT):
        i = kb.integers(0, len(exp_sys), len(exp_sys))
        ks.append(cohen_kappa_score(exp_sys.iloc[i], our_sys.iloc[i]))
        j = i[tm[i]]
        kt.append(cohen_kappa_score(exp_task.iloc[j], our_task.iloc[j]))
    R["H5_kappa_95ci"] = {"system": [float(np.percentile(ks, 2.5)), float(np.percentile(ks, 97.5))],
                          "task_on_mappable": [float(np.percentile(kt, 2.5)), float(np.percentile(kt, 97.5))]}

    # Ruler B: NMF topics depend on the pool and the initialisation, so refit with other seeds
    ruler_b = []
    for sd in range(5):
        r_ = np.random.default_rng(100 + sd)
        pi_ = np.concatenate([r_.choice(np.flatnonzero(lab.benchmark == b), N_EQ, replace=False) for b in ALL])
        L_ = LexicalRuler(n_topics=30, seed=100 + sd).fit([texts[i] for i in pi_]).transform(texts)
        row = {b: cv.effective_number(cv.profile(L_[(lab.benchmark == b).values])) for b in ALL}
        row["ami_pooled"] = adjusted_mutual_info_score(lab.system, L_.argmax(1))
        ruler_b.append(row)
    rb = pd.DataFrame(ruler_b)
    R["ruler_b_seed_range"] = {c: [float(rb[c].min()), float(rb[c].max())] for c in rb.columns}
    R["ruler_b_medmcqa_broadest_in_all_seeds"] = bool((rb[ALL].idxmax(axis=1) == "medmcqa").all())
    S["robustness_post_hoc"] = R

    lab.drop(columns=["cell"]).to_csv(f"{OUT}/tables/items_labeled.csv", index=False)
    S["unclassified_task_rate"] = lab.groupby("benchmark").apply(lambda d: (d.task == "unclassified").mean()).to_dict()
    with open(f"{OUT}/summary.json", "w") as f:
        json.dump(S, f, indent=2, default=float)
    print(json.dumps({k: v.get("verdict") for k, v in S.items() if isinstance(v, dict) and "verdict" in v}, indent=2))

    from figures import make_figures  # noqa: E402
    make_figures(shares, profiles, S, cells, MC, ALL, NAMES, OUT)


if __name__ == "__main__":
    main()
