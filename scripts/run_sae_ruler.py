"""Ruler C on a GPU (a Colab T4 is enough). NOT run for the committed results.

    python scripts/run_sae_ruler.py                       # reproduction: layer 20, 16k
    python scripts/run_sae_ruler.py --items items/gap_items_draft.jsonl

Writes results/sae/layer<L>_<W>.npz (the raw items x features matrix, so every later analysis
reuses one GPU pass), then prints:
  1. Competency-Gaps coverage across the four benchmarks: missing / under / over-represented
     feature counts, and per-benchmark chi for the reproduction milestone;
  2. clustered-concept breadth per benchmark, comparable to Rulers A and B.
Feature labels come from Neuronpedia (gemma-2-2b / 20-gemmascope-res-16k) and are added by hand
in the notebook, not here.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from cartography import coverage as cv  # noqa: E402
from cartography import data, sae  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--layer", type=int, default=20)
ap.add_argument("--width", default="16k")
ap.add_argument("--clusters", type=int, default=200)
ap.add_argument("--per-benchmark", type=int, default=1000)
ap.add_argument("--items", default=None, help="optional extra JSONL items to encode (e.g. gap items)")
args = ap.parse_args()

items, _ = data.load_all(0)
rng = np.random.default_rng(0)
by_b = {}
for it in items:
    by_b.setdefault(it["benchmark"], []).append(it)
chosen = [it for b, its in by_b.items() for it in rng.choice(its, min(args.per_benchmark, len(its)), replace=False)]
if args.items:
    chosen += [json.loads(l) for l in open(args.items)]

model, enc, hook = sae.load(args.layer, args.width)
F = sae.encode([data.item_text(it) for it in chosen], model, enc, hook)
os.makedirs("results/sae", exist_ok=True)
np.savez_compressed(f"results/sae/layer{args.layer}_{args.width}.npz", F=F,
                    ids=np.array([it["id"] for it in chosen]),
                    benchmark=np.array([it["benchmark"] for it in chosen]))

bench = np.array([it["benchmark"] for it in chosen])
real = [b for b in by_b]
cg = cv.competency_gap_coverage({b: F[bench == b] for b in real})
print(f"features: {F.shape[1]}  missing: {cg['missing'].sum()}  under: {cg['under'].sum()}  over: {cg['over'].sum()}")

clusters = sae.feature_clusters(enc, args.clusters)
M = sae.to_concepts(F, clusters, args.clusters)
for b in sorted(set(bench)):
    p = cv.profile(M[bench == b])
    print(f"{b:12s} eff_concepts={cv.effective_number(p):7.1f}  top3={cv.top_share(p):.2f}  "
          f"concepts>=1%={cv.cells_covered(p)}")
