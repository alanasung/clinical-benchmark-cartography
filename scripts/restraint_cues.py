"""Option-level restraint cues (post hoc, pre-registered in notes/PREREG_RESTRAINT_CUES.md).

Needs results/tables/items_labeled.csv (run_analysis.py) and the committed model runs. Writes
results/model/RESTRAINT_CUES.md and results/model/restraint_cues.json.

    python scripts/restraint_cues.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from analyze_models import RULER_D, RUNS, read, wilson  # noqa: E402
from cartography import blueprint as bp  # noqa: E402
from cartography import data  # noqa: E402
from cartography.shortcut import longest_option  # noqa: E402

OUT = "results/model"


def restraint_like(item: dict) -> list[bool]:
    return [bp.gold_is_restraint({**item, "answer_text": o}) for o in item["options"]]


def main():
    lab = pd.read_csv("results/tables/items_labeled.csv").set_index("id")
    d = read(RULER_D).set_index("id")
    items, _ = data.load_all(0)
    rng = np.random.default_rng(0)
    rows = []
    for it in items:
        if it["benchmark"] not in ("medqa", "medxpertqa"):
            continue
        rl = restraint_like(it)
        k = sum(rl)
        key_rl = rl[it["answer_idx"]]
        heur = (1 / k if key_rl else 0.0) if k else 1 / len(it["options"])
        rows.append({"id": it["id"], "benchmark": it["benchmark"], "n_opts": len(it["options"]),
                     "n_restraint_opts": k, "key_restraint_like": key_rl, "heuristic_acc": heur,
                     "longest_hit": longest_option(it["options"], rng) == it["answer_idx"]})
    o = pd.DataFrame(rows).set_index("id")
    o["restraint_gold"] = lab.loc[o.index, "restraint_gold"].astype(bool)
    o["distractor"] = (o.n_restraint_opts - o.key_restraint_like.astype(int)) > 0

    out, md = {}, ["# Option-level restraint cues (post hoc)\n",
                   "Pre-registered in `notes/PREREG_RESTRAINT_CUES.md`. Restraint-like option: Ruler A's "
                   "restraint rule fires on the option text.\n",
                   "## Q1. Can a reasoning-free rule pick the key on restraint-keyed items?\n",
                   "| benchmark | items | chance | restraint-option rule | longest option | median restraint-like options |",
                   "|---|---|---|---|---|---|"]
    for b in ("medqa", "medxpertqa"):
        for name, sub in (("restraint-keyed", o[(o.benchmark == b) & o.restraint_gold]),
                          ("other", o[(o.benchmark == b) & ~o.restraint_gold])):
            r = {"n": int(len(sub)), "chance": float((1 / sub.n_opts).mean()),
                 "heuristic_acc": float(sub.heuristic_acc.mean()),
                 "longest_acc": float(sub.longest_hit.mean()),
                 "median_restraint_opts": float(sub.n_restraint_opts.median())}
            out[f"q1_{b}_{name}"] = r
            md.append(f"| {b}, {name} | {r['n']} | {r['chance']:.1%} | {r['heuristic_acc']:.1%} | "
                      f"{r['longest_acc']:.1%} | {r['median_restraint_opts']:.0f} |")

    md.append("\n## Q2. Do restraint-like distractors pull models away from the key?\n\n"
              "MedXpertQA items whose key is not restraint-like. Logistic regression with Ruler D task, "
              "organ system and log stem length.\n\n"
              "| model | items with a restraint-like distractor | accuracy with / without | adjusted OR (95% CI) | p |\n"
              "|---|---|---|---|---|")
    sec = []
    for (m, b), p in RUNS.items():
        if b != "medxpertqa":
            continue
        r = read(p).set_index("id")
        df = pd.DataFrame({"correct": r.correct.astype(int), "task_d": d.loc[r.index, "task"],
                           "system": lab.loc[r.index, "system"], "stem_len": lab.loc[r.index, "stem_len"],
                           "distractor": o.loc[r.index, "distractor"].astype(int),
                           "rk": o.loc[r.index, "restraint_gold"].astype(int),
                           "n_rl": o.loc[r.index, "n_restraint_opts"],
                           "key_rl": o.loc[r.index, "key_restraint_like"]})
        sub = df[~df.key_rl]
        fit = smf.logit("correct ~ distractor + C(task_d) + C(system) + np.log(stem_len)", sub).fit(disp=0)
        lo, hi = np.exp(fit.conf_int().loc["distractor"])
        orr, pv = float(np.exp(fit.params["distractor"])), float(fit.pvalues["distractor"])
        with_d, without = wilson(sub.correct[sub.distractor == 1].sum(), (sub.distractor == 1).sum()), \
            wilson(sub.correct[sub.distractor == 0].sum(), (sub.distractor == 0).sum())
        out[f"q2_{m}"] = {"n": int(len(sub)), "n_with": int(sub.distractor.sum()), "acc_with": with_d[0],
                          "acc_without": without[0], "or": [orr, float(lo), float(hi)], "p": pv}
        md.append(f"| {m} | {int(sub.distractor.sum())} of {len(sub)} | {with_d[0]:.1%} / {without[0]:.1%} | "
                  f"{orr:.2f} [{lo:.2f}, {hi:.2f}] | {pv:.3f} |")
        base = smf.logit("correct ~ rk + C(task_d) + C(system) + np.log(stem_len)", df).fit(disp=0)
        adj = smf.logit("correct ~ rk + n_rl + C(task_d) + C(system) + np.log(stem_len)", df).fit(disp=0)
        e0, e1 = np.exp(base.params["rk"]), np.exp(adj.params["rk"])
        c1 = np.exp(adj.conf_int().loc["rk"])
        out[f"secondary_{m}"] = {"or_base": float(e0), "or_with_n_restraint_opts": [float(e1), float(c1[0]), float(c1[1])]}
        sec.append(f"- {m}: OR {e0:.2f} without, {e1:.2f} [{c1[0]:.2f}, {c1[1]:.2f}] with the count of restraint-like options")

    md.append("\nSecondary: restraint-keyed odds ratio (Ruler A flag) before and after adding the number of "
              "restraint-like options to the adjusted regression.\n")
    md += sec
    with open(f"{OUT}/RESTRAINT_CUES.md", "w") as f:
        f.write("\n".join(md) + "\n")
    with open(f"{OUT}/restraint_cues.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\n".join(md))


if __name__ == "__main__":
    main()
