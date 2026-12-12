"""H4: a solver with no reasoning at all.

It picks the option whose words co-occur most with the stem's words in a textbook-like corpus
(MedMCQA training questions, keys and explanations). It cannot follow a vignette, weigh
findings, or rule anything out. Whatever it gets right above chance, the benchmark is crediting
to *association*, not to clinical reasoning.

Leakage control: corpus documents that are near-duplicates (TF-IDF cosine >= 0.5) of any
evaluated item are removed before counting, and the number removed is reported. That number is
itself a redundancy measurement.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from .lexical import STOP

TOKEN = r"(?u)\b[a-zA-Z][a-zA-Z\-]{2,}\b"


def corpus_docs(rows: list[dict]) -> list[str]:
    docs = []
    for r in rows:
        opts = [r.get("opa"), r.get("opb"), r.get("opc"), r.get("opd")]
        key = opts[r["cop"] - 1] if r.get("cop") in (1, 2, 3, 4) else ""
        docs.append(f"{r['question']} {key} {(r.get('exp') or '')[:800]}")
    return docs


def dedupe(docs: list[str], eval_texts: list[str], threshold: float = 0.5):
    vec = TfidfVectorizer(stop_words=STOP, token_pattern=TOKEN, min_df=2, sublinear_tf=True)
    D = vec.fit_transform(docs)
    E = vec.transform(eval_texts)
    keep = np.ones(len(docs), bool)
    for start in range(0, E.shape[0], 500):
        sims = (E[start:start + 500] @ D.T).tocsr()
        sims.data[sims.data < threshold] = 0
        sims.eliminate_zeros()
        keep[np.unique(sims.indices)] = False
    return [d for d, k in zip(docs, keep) if k], int((~keep).sum())


class AssociationSolver:
    def __init__(self, docs: list[str], min_df: int = 3):
        self.vec = CountVectorizer(stop_words=STOP, token_pattern=TOKEN, min_df=min_df, binary=True)
        X = self.vec.fit_transform(docs).astype(np.float32)
        self.X = sparse.csc_matrix(X)
        self.N = X.shape[0]
        self.df = np.asarray(X.sum(0)).ravel()
        self.vocab = self.vec.vocabulary_
        self.analyze = self.vec.build_analyzer()

    def _ids(self, text: str) -> list[int]:
        return sorted({self.vocab[t] for t in self.analyze(text) if t in self.vocab})

    def scores(self, stem: str, options: list[str]) -> np.ndarray:
        S = self._ids(stem)
        O = [self._ids(o) for o in options]
        allO = sorted({i for ids in O for i in ids})
        if not S or not allO:
            return np.zeros(len(options))
        C = (self.X[:, S].T @ self.X[:, allO]).toarray()
        with np.errstate(divide="ignore", invalid="ignore"):
            pmi = np.log(C * self.N / np.outer(self.df[S], self.df[allO]))
        ppmi = np.where(C > 0, np.maximum(pmi, 0), 0)
        col = {t: j for j, t in enumerate(allO)}
        out = []
        for ids in O:
            out.append(ppmi[:, [col[i] for i in ids]].mean() if ids else 0.0)
        return np.array(out)

    def predict(self, stem: str, options: list[str], rng: np.random.Generator) -> int:
        s = self.scores(stem, options)
        best = np.flatnonzero(s == s.max())
        return int(rng.choice(best))  # random tie-break so position bias can't help


def longest_option(options: list[str], rng: np.random.Generator) -> int:
    L = np.array([len(o) for o in options])
    return int(rng.choice(np.flatnonzero(L == L.max())))
