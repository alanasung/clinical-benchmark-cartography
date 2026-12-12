import pandas as pd
from sklearn.metrics import cohen_kappa_score

h = pd.read_csv("annotation/sheet_to_label.csv").dropna(subset=["human_task"])
r = pd.read_csv("results/tables/items_labeled.csv")[["id", "task", "restraint_gold"]]
m = h.merge(r, on="id")
print(f"n={len(m)}  task kappa={cohen_kappa_score(m.human_task, m.task):.2f}  "
      f"agreement={(m.human_task == m.task).mean():.0%}")
if m.human_restraint.notna().any():
    hr = m.human_restraint.astype(str).str.lower().isin(["1", "true", "yes", "y"])
    print(f"restraint: precision={(hr & m.restraint_gold).sum() / max(m.restraint_gold.sum(), 1):.2f} "
          f"recall={(hr & m.restraint_gold).sum() / max(hr.sum(), 1):.2f}")
print(pd.crosstab(m.human_task, m.task))
