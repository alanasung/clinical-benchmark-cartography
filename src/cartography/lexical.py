"""Ruler B: a data-driven lexical concept space (TF-IDF + NMF).

Model-free and unsupervised. It sees which words co-occur and nothing about meaning, which is
exactly why it is useful next to Ruler A (expert-defined) and Ruler C (model-relative): its
failure modes are different from both.

Fit on a *balanced* pool (the same number of items from each benchmark) so that no benchmark
gets to define the coordinate system it is then measured in.
"""
from __future__ import annotations

import numpy as np
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

# Words that carry exam format, not medical content
EXAM_STOP = {
    "following", "likely", "patient", "year", "old", "man", "woman", "presents", "physician",
    "examination", "history", "shows", "appropriate", "best", "step", "next", "true", "false",
    "except", "seen", "common", "commonly", "case", "cases", "used", "use", "given", "ans",
    "correct", "statement", "statements", "option", "options", "answer", "choose", "type", "days",
    "day", "weeks", "week", "months", "month", "years", "mg", "dl", "mm", "hg", "min", "ml",
    "temperature", "pulse", "respirations", "blood", "pressure", "brought", "department",
    "emergency", "complains", "reports", "time", "past", "ago", "normal", "showed", "performed",
}
STOP = list(ENGLISH_STOP_WORDS | EXAM_STOP)


class LexicalRuler:
    def __init__(self, n_topics: int = 30, seed: int = 0):
        self.n_topics = n_topics
        self.vec = TfidfVectorizer(stop_words=STOP, min_df=5, max_df=0.3, sublinear_tf=True,
                                   token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z\-]{2,}\b", max_features=20000)
        self.nmf = NMF(n_components=n_topics, init="nndsvda", random_state=seed, max_iter=400)

    def fit(self, texts: list[str]):
        X = self.vec.fit_transform(texts)
        self.nmf.fit(X)
        return self

    def transform(self, texts: list[str]) -> np.ndarray:
        W = self.nmf.transform(self.vec.transform(texts))
        s = W.sum(1, keepdims=True)
        s[s == 0] = 1
        return W / s  # each item is a distribution over topics

    def topic_names(self, k: int = 5) -> list[str]:
        vocab = np.array(self.vec.get_feature_names_out())
        return [" ".join(vocab[np.argsort(-c)[:k]]) for c in self.nmf.components_]
