"""Hand-validation of Ruler A. Draws 150 items (50 per multiple-choice benchmark), hides the
ruler's labels, and writes a CSV to fill in. Then annotation/score.py computes Cohen's kappa.

    python annotation/make_sheet.py     # -> annotation/sheet_to_label.csv
    (fill in human_task, human_restraint in a spreadsheet)
    python annotation/score.py
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from cartography import blueprint as bp  # noqa: E402
from cartography import data  # noqa: E402

items, _ = data.load_all(0)
rng = np.random.default_rng(1)
rows = []
for b in ["medmcqa", "medqa", "medxpertqa"]:
    pool = [it for it in items if it["benchmark"] == b]
    for it in rng.choice(pool, 50, replace=False):
        rows.append({"id": it["id"], "stem": it["stem"], "options": " || ".join(it["options"]),
                     "answer": it["answer_text"], "human_task": "", "human_restraint": ""})
pd.DataFrame(rows).to_csv("annotation/sheet_to_label.csv", index=False)
print("task values:", ", ".join(t for t in bp.TASKS if t != "unclassified"))
