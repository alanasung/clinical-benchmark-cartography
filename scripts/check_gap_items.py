"""Validate the draft gap items with the instruments the project already has.

1. Ruler A: does each item land in the cell it was written for? (model-free check)
2. Restraint flag: is the key recognised as restraint/escalation?
3. Item-writing flaws: is the key the longest option, or at any fixed length rank? (a test-wise
   shortcut; fixing "longest" by hand can overshoot into "second longest")
4. Association solver: a reasoning-free solver should be near chance on items that need judgment.

Ruler C (do the items activate the SAE features of the under-covered region?) and model accuracy
(do models that saturate MedQA miss these?) are in scripts/run_sae_ruler.py and eval/.
"""
import json
import os
import sys

import numpy as np
from scipy.stats import chisquare

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from cartography import blueprint as bp  # noqa: E402
from cartography import data  # noqa: E402
from cartography.shortcut import AssociationSolver, corpus_docs, dedupe, longest_option  # noqa: E402

items = [json.loads(l) for l in open("items/gap_items_draft.jsonl")]
rng = np.random.default_rng(0)
_, corpus = data.load_medmcqa(0)
docs, _ = dedupe(corpus_docs(corpus), [it["stem"] for it in items])
solver = AssociationSolver(docs)
rows = []
for it in items:
    lab = bp.label(it, data.item_text(it))
    L = [len(o) for o in it["options"]]
    rows.append(dict(id=it["id"], target_task=it["target_task"], ruler_task=lab["task"],
                     target_system=it["target_system"], ruler_system=lab["system"],
                     target_population=it["target_population"], ruler_population=lab["population"],
                     restraint_key=lab["restraint_gold"],
                     key_is_longest=L[it["answer_idx"]] == max(L),
                     key_length_rank=sum(x < L[it["answer_idx"]] for x in L),
                     assoc_correct=solver.predict(it["stem"], it["options"], rng) == it["answer_idx"]))
import pandas as pd  # noqa: E402
df = pd.DataFrame(rows)
df.to_csv("results/tables/gap_items_check.csv", index=False)
summary = {
    "n": len(df),
    "task_match": float((df.target_task == df.ruler_task).mean()),
    "system_match": float((df.target_system == df.ruler_system).mean()),
    "population_match": float((df.target_population == df.ruler_population).mean()),
    "restraint_key_detected": float(df.restraint_key.mean()),
    "key_is_longest_option": float(df.key_is_longest.mean()),
    # 0 = shortest option; with 5 options each rank should hold about a fifth of keys
    "key_length_rank_counts": np.bincount(df.key_length_rank, minlength=5).tolist(),
    "best_fixed_length_rank_acc": float(np.bincount(df.key_length_rank, minlength=5).max() / len(df)),
    "key_length_rank_uniform_p": float(chisquare(np.bincount(df.key_length_rank, minlength=5)).pvalue),
    "association_solver_acc": float(df.assoc_correct.mean()), "chance": 0.2,
}
json.dump(summary, open("results/gap_items_summary.json", "w"), indent=2)
print(json.dumps(summary, indent=2))
print(df[df.target_task != df.ruler_task][["id", "target_task", "ruler_task"]])
