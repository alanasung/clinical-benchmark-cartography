"""Ruler-agnostic coverage metrics.

Every ruler produces the same thing: a matrix M (items x concepts) whose rows are each item's
distribution over concepts (one-hot for a hard ruler, soft for NMF or SAE). Everything below
works on that matrix, so a new ruler only has to produce it.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.distance import jensenshannon
from scipy.stats import spearmanr


def profile(M: np.ndarray) -> np.ndarray:
    """A benchmark's footprint: average concept distribution over its items."""
    p = M.mean(0)
    return p / p.sum()


def effective_number(p: np.ndarray) -> float:
    """exp(Shannon entropy). 'How many concepts, if they were equally used.'"""
    p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


def gini(p: np.ndarray) -> float:
    x = np.sort(p)
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


def top_share(p: np.ndarray, k: int = 3) -> float:
    return float(np.sort(p)[::-1][:k].sum())


def cells_covered(p: np.ndarray, threshold: float = 0.01) -> int:
    return int((p >= threshold).sum())


def jsd(p: np.ndarray, q: np.ndarray) -> float:
    return float(jensenshannon(p, q, base=2) ** 2)


def novel_mass(new: np.ndarray, old: np.ndarray, threshold: float = 0.01) -> float:
    """Share of the new benchmark's mass in concepts the old one barely touches."""
    return float(new[old < threshold].sum())


def footprint_spearman(p: np.ndarray, q: np.ndarray) -> float:
    return float(spearmanr(p, q).correlation)


def one_hot(labels: list[str], vocab: list[str]) -> np.ndarray:
    idx = {v: i for i, v in enumerate(vocab)}
    M = np.zeros((len(labels), len(vocab)))
    for r, l in enumerate(labels):
        M[r, idx[l]] = 1
    return M


def bootstrap(M: np.ndarray, stat, n: int = 1000, size: int | None = None, seed: int = 0):
    """Point estimate on a size-`size` resample plus a 95% interval."""
    rng = np.random.default_rng(seed)
    size = size or len(M)
    vals = np.array([stat(profile(M[rng.integers(0, len(M), size)])) for _ in range(n)])
    return float(np.median(vals)), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


# Metrics from the two SAE papers this project builds on, implemented so they can be unit-tested
# without a GPU. Inputs are items x features matrices of length-normalised SAE activations.
EPS = float(np.exp(-5))


def competency_gap_coverage(S_by_bench: dict[str, np.ndarray]) -> dict:
    """Benchmark coverage as defined in Competency Gaps (arXiv:2512.20638).

    chi(b, c) = sum_i s~_{c,i} / mean_{c'} sum_i s~_{c',i}
    X(c)      = (1/|B|) * sum_{b in B_c} chi(b, c), where B_c = benchmarks activating c
                (the paper normalises by |B| although the sum runs over B_c; we follow it)
    missing   : X(c) < e^-5;  under / over-represented : bottom / top decile of the rest
    """
    B = list(S_by_bench)
    chi = {}
    for b, S in S_by_bench.items():
        tot = S.sum(0)
        chi[b] = tot / max(tot.mean(), 1e-12)
    X = np.sum([chi[b] for b in B], 0) / len(B)
    missing = X < EPS
    rest = np.flatnonzero(~missing)
    lo, hi = np.percentile(X[rest], [10, 90]) if len(rest) else (0, 0)
    return {"chi": chi, "X": X, "missing": missing,
            "under": (~missing) & (X <= lo), "over": (~missing) & (X >= hi)}


def blindspot_delta(S_bench: np.ndarray, S_ref: np.ndarray) -> np.ndarray:
    """Suppressed / exaggerated score ported from Conceptual Blindspots (arXiv:2506.19708):
    delta(c) = sigmoid(E_bench[s_c] - E_ref[s_c]); < 0.1 suppressed, > 0.9 exaggerated.

    That paper compares paired samples (a caption's real vs generated image). Benchmarks have no
    pairing, so the reference must be a corpus of the *domain* (e.g. clinical guideline or case
    text). Choosing and defending that reference is an open design question, not settled here.
    Activation scales differ by feature, so we z-score each feature on the reference first;
    without that, the 0.1 / 0.9 thresholds mean different things for different features.
    """
    mu, sd = S_ref.mean(0), S_ref.std(0) + 1e-8
    d = (S_bench.mean(0) - mu) / sd
    return 1 / (1 + np.exp(-d))
