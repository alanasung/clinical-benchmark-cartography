"""Ruler C: SAE concept space. Needs a GPU; NOT run for the committed results.

Follows the Competency Gaps pipeline (Bohacek et al., "Uncovering Competency Gaps in Large
Language Models and Their Benchmarks", arXiv:2512.20638) as closely as the public description
allows, so that the first milestone is a *reproduction*, not a new method:

* Gemma 2 2B with a Gemma Scope residual-stream SAE at layer 20 (the depth that paper used to
  match Llama 3.1 8B layer 19). We use the base model with the base-model SAE; the paper reports
  Gemma 2 2B-Instruct, so the first check is whether this choice changes the map.
* Item encoding: per-concept activation summed over tokens and divided by sequence length,
  s~_{c,i} = sum_j SAE(x_ij, c) / |x_i|. All features are kept (no top-k).
* Coverage chi_bench(b, c) and the missing / under / over-represented definitions live in
  coverage.py (competency_gap_coverage) so they can be checked without a GPU.

Two additions of mine, both optional and both reported separately from the reproduction:

* feature_clusters(): merges features whose decoder directions point the same way, so that
  near-duplicate features don't inflate breadth on ~1,000-item benchmarks.
* Benchmark-vs-reference blind spots (coverage.blindspot_delta), porting the suppressed /
  exaggerated score from "Uncovering Conceptual Blindspots in Generative Image Models Using
  Sparse Autoencoders" (arXiv:2506.19708) from images to benchmark items.

Run on a free Colab T4 (about 25 minutes for 4 x 1,000 items):

    pip install sae-lens transformer-lens
    huggingface-cli login            # Gemma weights are gated: accept the licence first
    python scripts/run_sae_ruler.py --layer 20 --width 16k
"""
from __future__ import annotations

import numpy as np


def load(layer: int = 20, width: str = "16k", device: str = "cuda"):
    from sae_lens import SAE
    from transformer_lens import HookedTransformer

    model = HookedTransformer.from_pretrained("gemma-2-2b", device=device)
    out = SAE.from_pretrained(
        release="gemma-scope-2b-pt-res-canonical",
        sae_id=f"layer_{layer}/width_{width}/canonical",
        device=device,
    )
    sae = out[0] if isinstance(out, tuple) else out  # sae_lens < 6 returns a tuple
    return model, sae, f"blocks.{layer}.hook_resid_post"


def encode(texts: list[str], model, sae, hook: str, max_tokens: int = 1024) -> np.ndarray:
    """items x features matrix of length-normalised activation sums (BOS excluded)."""
    import torch

    rows = []
    with torch.no_grad():
        for t in texts:
            toks = model.to_tokens(t, prepend_bos=True)[:, :max_tokens]
            _, cache = model.run_with_cache(toks, names_filter=[hook])
            acts = sae.encode(cache[hook][0, 1:])        # (tokens, features)
            rows.append((acts.sum(0) / acts.shape[0]).float().cpu().numpy())
    return np.stack(rows)


def feature_clusters(sae, n_clusters: int = 200, seed: int = 0) -> np.ndarray:
    from sklearn.cluster import KMeans

    W = sae.W_dec.detach().float().cpu().numpy()
    W = W / np.linalg.norm(W, axis=1, keepdims=True)
    return KMeans(n_clusters=n_clusters, random_state=seed, n_init=4).fit_predict(W)


def to_concepts(F: np.ndarray, clusters: np.ndarray, n_clusters: int) -> np.ndarray:
    """Clustered version, as an items x concepts distribution for the generic metrics."""
    M = np.zeros((F.shape[0], n_clusters))
    for c in range(n_clusters):
        M[:, c] = F[:, clusters == c].sum(1)
    s = M.sum(1, keepdims=True)
    s[s == 0] = 1
    return M / s
