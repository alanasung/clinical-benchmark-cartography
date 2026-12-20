"""Post-hoc analysis of the full-benchmark model runs and the LLM task ruler (Ruler D).

None of this was pre-registered. It reads results/tables/items_labeled.csv (from run_analysis.py),
results/model/*_all_*.jsonl and results/llm_ruler/labels_*.jsonl, and writes
results/model/ANALYSIS.md and results/model/analysis.json.

    python scripts/analyze_models.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from sklearn.metrics import cohen_kappa_score

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from cartography import blueprint as bp  # noqa: E402
from cartography import coverage as cv  # noqa: E402
from cartography import data  # noqa: E402

RUNS = {("haiku", "medqa"): "results/model/medqa_all_claude-haiku-5-5.jsonl",
        ("haiku", "medxpertqa"): "results/model/medxpertqa_all_claude-haiku-5-5.jsonl",
        ("sonnet", "medxpertqa"): "results/model/medxpertqa_all_claude-sonnet-5-5.jsonl"}
RULER_D = "results/llm_ruler/labels_claude-haiku-5-5.jsonl"
TASKS = [t for t in bp.TASKS if t != "unclassified"]
N_BOOT, SEED = 2000, 0


def wilson(k, n):
    lo, hi = (stats.binomtest(int(k), int(n)).proportion_ci(method="wilson") if n else (np.nan, np.nan))
    return k / n if n else np.nan, lo, hi


def fmt(p, lo, hi, pct=True):
    s = 100 if pct else 1
    return f"{p * s:.1f}% [{lo * s:.1f}, {hi * s:.1f}]" if pct else f"{p:.2f} [{lo:.2f}, {hi:.2f}]"


def read(path):
    return pd.DataFrame([json.loads(line) for line in open(path)])


def lr_task_effect(df):
    """Likelihood-ratio test: does task add to system in predicting correctness?"""
    df = df[df.task != "unclassified"].assign(correct=lambda x: x.correct.astype(int))
    keep = df.task.value_counts()[lambda s: s >= 20].index
    df = df[df.task.isin(keep)]
    full = smf.logit("correct ~ C(task) + C(system)", df).fit(disp=0)
    red = smf.logit("correct ~ C(system)", df).fit(disp=0)
    lr = 2 * (full.llf - red.llf)
    dof = full.df_model - red.df_model
    return float(lr), int(dof), float(stats.chi2.sf(lr, dof))


def breadth_ci(tasks, rng):
    M = cv.one_hot(list(tasks), bp.TASKS)
    vals = [cv.effective_number(cv.profile(M[rng.integers(0, len(M), len(M))])) for _ in range(N_BOOT)]
    return cv.effective_number(cv.profile(M)), *np.percentile(vals, [2.5, 97.5])


def main():
    lab = pd.read_csv("results/tables/items_labeled.csv").set_index("id")
    out, md = {}, ["# Full-benchmark model runs and a second task ruler (post hoc)\n"]
    rng = np.random.default_rng(SEED)

    # 1. accuracy
    md.append("## Accuracy on every item\n\n| model | benchmark | items | accuracy (95% Wilson) |\n|---|---|---|---|")
    runs = {}
    for (m, b), p in RUNS.items():
        r = read(p).set_index("id")
        r["task"], r["system"] = lab.loc[r.index, "task"], lab.loc[r.index, "system"]
        runs[(m, b)] = r
        acc = wilson(r.correct.sum(), len(r))
        out[f"acc_{m}_{b}"] = acc
        md.append(f"| {m} | {b} | {len(r)} | {fmt(*acc)} |")

    # 2. is the harder benchmark harder everywhere, or in particular tasks?
    md.append("\n## MedXpertQA accuracy by Ruler A task\n\n| task | items | Haiku 5.5 | Sonnet 5.5 |\n|---|---|---|---|")
    h, s = runs[("haiku", "medxpertqa")], runs[("sonnet", "medxpertqa")]
    for t in bp.TASKS:
        n = int((h.task == t).sum())
        if n < 20:
            continue
        md.append(f"| {t} | {n} | {fmt(*wilson(h[h.task == t].correct.sum(), n))} | "
                  f"{fmt(*wilson(s[s.task == t].correct.sum(), n))} |")
    for m, r in (("haiku", h), ("sonnet", s)):
        out[f"lr_task_{m}"] = lr_task_effect(r)
    mq = runs[("haiku", "medqa")]
    out["lr_task_haiku_medqa"] = lr_task_effect(mq)
    md.append("\nDoes task predict correctness once organ system is controlled for (logistic regression, "
              "likelihood-ratio test, tasks with 20+ items)?\n")
    for k, v in out.items():
        if k.startswith("lr_task"):
            md.append(f"- {k[8:]}: LR = {v[0]:.1f}, df = {v[1]}, p = {v[2]:.3g}")

    # 3. restraint-keyed items
    md.append("\n## Restraint- or escalation-keyed items (Ruler A)\n\n"
              "| model | benchmark | restraint-keyed | other items | difference (Newcombe 95% CI) |\n|---|---|---|---|---|")
    for (m, b), r in runs.items():
        rk = lab.loc[r.index, "restraint_gold"].astype(bool).values
        a, c = r.correct.values[rk], r.correct.values[~rk]
        pa, pc = wilson(a.sum(), len(a)), wilson(c.sum(), len(c))
        d = pa[0] - pc[0]
        lo = d - np.sqrt((pa[0] - pa[1]) ** 2 + (pc[2] - pc[0]) ** 2)
        hi = d + np.sqrt((pa[2] - pa[0]) ** 2 + (pc[0] - pc[1]) ** 2)
        out[f"restraint_{m}_{b}"] = {"n": int(len(a)), "acc": pa[0], "acc_other": pc[0], "diff": [d, lo, hi]}
        md.append(f"| {m} | {b} | {fmt(*pa)} (n = {len(a)}) | {fmt(*pc)} | {d * 100:+.1f} [{lo * 100:+.1f}, {hi * 100:+.1f}] |")

    d = read(RULER_D).set_index("id")
    for m, r in (("haiku", h), ("sonnet", s)):
        agree = lab.loc[r.index, "restraint_gold"].astype(bool) & d.loc[r.index, "restraint_key"].fillna(False).astype(bool)
        neither = ~lab.loc[r.index, "restraint_gold"].astype(bool) & ~d.loc[r.index, "restraint_key"].fillna(False).astype(bool)
        out[f"restraint_both_rulers_{m}"] = [int(agree.sum()), float(r.correct[agree].mean()), float(r.correct[neither].mean())]
        md.append(f"\n{m}, MedXpertQA items both rulers call restraint-keyed: {r.correct[agree].mean():.1%} correct "
                  f"(n = {int(agree.sum())}), against {r.correct[neither].mean():.1%} on items neither does.")

    # Ruler A files restraint-keyed management items under clinical_judgment, so adjusting for its
    # task would partly adjust for the restraint flag itself; Ruler D's task label is independent of it.
    md.append("\nAdjusted for Ruler D task, organ system and log stem length (logistic regression), "
              "odds ratio for a correct answer on restraint-keyed MedXpertQA items:\n")
    for m, r in (("haiku", h), ("sonnet", s)):
        df = pd.DataFrame({"correct": r.correct.astype(int), "rk": lab.loc[r.index, "restraint_gold"].astype(int),
                           "task_d": d.loc[r.index, "task"], "system": r.system,
                           "stem_len": lab.loc[r.index, "stem_len"]})
        fit = smf.logit("correct ~ rk + C(task_d) + C(system) + np.log(stem_len)", df).fit(disp=0)
        lo, hi = np.exp(fit.conf_int().loc["rk"])
        orr, p = float(np.exp(fit.params["rk"])), float(fit.pvalues["rk"])
        out[f"restraint_adjusted_or_{m}"] = [orr, float(lo), float(hi), p]
        md.append(f"- {m}: OR {orr:.2f} [{lo:.2f}, {hi:.2f}], p = {p:.3f}")

    # 4. difficulty split: do the items a model fails cover different tasks from the ones it solves?
    md.append("\n## Task breadth of solved vs failed MedXpertQA items\n\n"
              "If MedXpertQA is the same slice at higher difficulty, the items a model fails should have the "
              "same task mix as the items it solves. Effective number of tasks (Ruler A), bootstrap 95% CI, "
              "and the Jensen-Shannon distance between the two task mixes with a permutation p-value "
              "(2,000 label shuffles).\n\n| model | solved: breadth | failed: breadth | JS distance | p |\n|---|---|---|---|---|")
    for m, r in (("haiku", h), ("sonnet", s)):
        ok, bad = r[r.correct].task, r[~r.correct].task
        b_ok, b_bad = breadth_ci(ok, rng), breadth_ci(bad, rng)
        P = lambda x: cv.profile(cv.one_hot(list(x), bp.TASKS))  # noqa: E731
        obs = cv.jsd(P(ok), P(bad))
        allt, k = r.task.values, len(ok)
        null = []
        for _ in range(N_BOOT):
            perm = rng.permutation(allt)
            null.append(cv.jsd(P(perm[:k]), P(perm[k:])))
        pval = float((np.sum(np.array(null) >= obs) + 1) / (N_BOOT + 1))
        out[f"split_{m}"] = {"solved": b_ok, "failed": b_bad, "jsd": obs, "p": pval}
        md.append(f"| {m} | {fmt(*b_ok, pct=False)} | {fmt(*b_bad, pct=False)} | {obs:.3f} | {pval:.3g} |")
    both_fail = h.index[(~h.correct) & (~s.correct.reindex(h.index))]
    md.append(f"\nItems both models fail: {len(both_fail)} of {len(h)}; their task breadth "
              f"{fmt(*breadth_ci(h.loc[both_fail].task, rng), pct=False)} against "
              f"{fmt(*breadth_ci(mq.task, rng), pct=False)} for all of MedQA.")

    # 5. Ruler D
    md.append("\n## Ruler D: an LLM task ruler (Haiku 5.5, one label per item)\n")
    items, _ = data.load_all(0)
    meta = {it["id"]: it["meta"] for it in items if it["benchmark"] == "medxpertqa"}
    mx_ids = [i for i in d.index if i in meta]
    exp = pd.Series([bp.MXQA_TASK_MAP[meta[i]["expert_task"]] for i in mx_ids], index=mx_ids)

    def to3(t):
        return bp.RULER_TO_MXQA_TASK.get(t, t)

    rows = []
    for name, lbl in (("Ruler A (regex)", lab.loc[mx_ids, "task"]), ("Ruler D (LLM)", d.loc[mx_ids, "task"])):
        m3 = lbl.map(to3)
        mask = m3.isin(["diagnosis", "management", "recall_mechanism"])
        k = cohen_kappa_score(exp[mask], m3[mask])
        ks = []
        idx = np.flatnonzero(mask.values)
        for _ in range(N_BOOT):
            bi = rng.choice(idx, len(idx))
            ks.append(cohen_kappa_score(exp.values[bi], m3.values[bi]))
        rows.append((name, mask.mean(), k, *np.percentile(ks, [2.5, 97.5])))
        out[f"kappa_vs_experts_{name.split()[1]}"] = [k, *np.percentile(ks, [2.5, 97.5])]
    md.append("Agreement with MedXpertQA's expert task labels (Diagnosis / Treatment / Basic Science), on items "
              "each ruler maps into those three:\n\n| ruler | share mappable | kappa (95% CI) |\n|---|---|---|")
    for name, share, k, lo, hi in rows:
        md.append(f"| {name} | {share:.2f} | {k:.2f} [{lo:.2f}, {hi:.2f}] |")
    common = d.index.intersection(lab.index)
    kad = cohen_kappa_score(lab.loc[common, "task"], d.loc[common, "task"].fillna("unclassified"))
    out["kappa_A_vs_D_10class"] = kad
    md.append(f"\nRuler A vs Ruler D on all {len(common)} multiple-choice items, 10 task classes: kappa {kad:.2f}.")

    def h1(task_of):
        q = task_of[[i for i in task_of.index if i.startswith("medqa")]]
        x = task_of[[i for i in task_of.index if i.startswith("medxpertqa")]]
        Mq, Mx = cv.one_hot(list(q), bp.TASKS), cv.one_hot(list(x), bp.TASKS)
        r = cv.effective_number(cv.profile(Mx)) / cv.effective_number(cv.profile(Mq))
        rs = [cv.effective_number(cv.profile(Mx[rng.integers(0, len(Mx), len(Mx))])) /
              cv.effective_number(cv.profile(Mq[rng.integers(0, len(Mq), len(Mq))])) for _ in range(N_BOOT)]
        return r, *np.percentile(rs, [2.5, 97.5]), cv.effective_number(cv.profile(Mq)), cv.effective_number(cv.profile(Mx))

    hA, hD = h1(lab.loc[common, "task"]), h1(d.loc[common, "task"].fillna("unclassified"))
    out["H1_ruler_A"], out["H1_ruler_D"] = hA, hD
    md.append("\nH1 (pre-registered band 0.8 to 1.2 for the MedXpertQA / MedQA ratio of effective task counts) under each ruler:\n\n"
              "| ruler | MedQA breadth | MedXpertQA breadth | ratio (95% CI) |\n|---|---|---|---|")
    for name, v in (("A", hA), ("D", hD)):
        md.append(f"| {name} | {v[3]:.2f} | {v[4]:.2f} | {v[0]:.2f} [{v[1]:.2f}, {v[2]:.2f}] |")

    md.append("\nH2 (restraint or escalation as the keyed answer) under each ruler, share of items (95% Wilson):\n\n"
              "| benchmark | Ruler A | Ruler D | both | A only | D only |\n|---|---|---|---|---|---|")
    for b in ("medmcqa", "medqa", "medxpertqa"):
        ids = [i for i in common if i.startswith(b + "-")]
        a = lab.loc[ids, "restraint_gold"].astype(bool)
        dd = d.loc[ids, "restraint_key"].fillna(False).astype(bool)
        out[f"H2_{b}"] = {"A": wilson(a.sum(), len(a)), "D": wilson(dd.sum(), len(dd)),
                          "both": int((a & dd).sum()), "A_only": int((a & ~dd).sum()), "D_only": int((~a & dd).sum())}
        md.append(f"| {b} | {fmt(*wilson(a.sum(), len(a)))} | {fmt(*wilson(dd.sum(), len(dd)))} | "
                  f"{int((a & dd).sum())} | {int((a & ~dd).sum())} | {int((~a & dd).sum())} |")

    with open("results/model/ANALYSIS.md", "w") as f:
        f.write("\n".join(md) + "\n")
    with open("results/model/analysis.json", "w") as f:
        json.dump(out, f, indent=1, default=float)
    print("\n".join(md))


if __name__ == "__main__":
    main()
