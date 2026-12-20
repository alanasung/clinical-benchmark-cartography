"""Model accuracy per coverage cell, and on the gap items. Needs ANTHROPIC_API_KEY.

    python eval/run_model.py --benchmark medqa --n 300
    python eval/run_model.py --benchmark medxpertqa --n 0      # every item, through the batch API
    python eval/run_model.py --gap-items
    python eval/run_model.py --gap-items --mock    # pipeline test only; output is labelled MOCK

This is what turns coverage maps into Bohacek-style competency gaps: accuracy where a benchmark
does probe, next to how much of the domain it probes. It is also the accuracy-matched
difficulty control for H1. The --mock mode answers at random and writes to results/mock/ so
mock numbers can never be mistaken for real ones.
"""
import argparse
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from cartography import blueprint as bp  # noqa: E402
from cartography import data  # noqa: E402

LETTERS = "ABCDEFGHIJ"
PROMPT = ("Answer the following medical exam question. Think briefly, then end with a line of the form "
          "'Answer: <letter>'.\n\n{stem}\n\n{options}")


def prompt(it):
    opts = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(it["options"]))
    return PROMPT.format(stem=it["stem"], options=opts)


def parse(text):
    m = re.findall(r"Answer:\s*\(?([A-J])\)?", text)
    return LETTERS.index(m[-1]) if m else -1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", choices=["medmcqa", "medqa", "medxpertqa"])
    ap.add_argument("--gap-items", action="store_true")
    ap.add_argument("--n", type=int, default=300, help="0 means every item")
    ap.add_argument("--model", default="claude-haiku-5-5")
    ap.add_argument("--mock", action="store_true")
    a = ap.parse_args()

    if a.gap_items:
        items, name = [json.loads(l) for l in open("items/gap_items_draft.jsonl")], "gap_items"
    else:
        all_items, _ = data.load_all(0)
        pool = [it for it in all_items if it["benchmark"] == a.benchmark]
        rng = np.random.default_rng(0)
        if a.n:
            items, name = list(rng.choice(pool, min(a.n, len(pool)), replace=False)), a.benchmark
        else:
            items, name = pool, a.benchmark + "_all"

    rng = np.random.default_rng(0)
    if a.mock:
        preds = [int(rng.integers(0, len(it["options"]))) for it in items]
        outdir = "results/mock"
    else:
        from live import Client, request
        client = Client("data/cache/model")
        preds = [parse(t) for t in client.many([request(a.model, prompt(it), max_tokens=4096) for it in items])]
        outdir = "results/model"
        print(f"cumulative API spend in cache: ${client.spend():.2f}")
    os.makedirs(outdir, exist_ok=True)
    rows = []
    for it, p in zip(items, preds):
        lab = bp.label(it, data.item_text(it))
        rows.append({"id": it["id"], "task": lab["task"], "system": lab["system"],
                     "restraint_gold": lab["restraint_gold"], "pred": p, "correct": p == it["answer_idx"], "unparsed": p == -1})
    out = f"{outdir}/{name}_{'MOCK' if a.mock else a.model}.jsonl"
    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    acc = np.mean([r["correct"] for r in rows])
    unparsed = sum(r["unparsed"] for r in rows)
    print(f"{'MOCK ' if a.mock else ''}{name}: accuracy {acc:.1%} on {len(rows)} items ({unparsed} unparsed) -> {out}")


if __name__ == "__main__":
    main()
