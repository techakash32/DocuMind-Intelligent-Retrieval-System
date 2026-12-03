"""Small dependency-free BM25 with an inverted index and an idf-weighted coverage helper."""
from __future__ import annotations

import math
from collections import Counter

import numpy as np


class BM25:
    def __init__(self, docs_tokens: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.n = len(docs_tokens)
        self.doc_len = np.array([len(t) for t in docs_tokens], dtype=np.float32)
        self.avgdl = float(self.doc_len.mean()) if self.n else 0.0
        self.doc_terms = [set(t) for t in docs_tokens]
        post: dict[str, list[tuple[int, int]]] = {}
        for i, toks in enumerate(docs_tokens):
            for term, tf in Counter(toks).items():
                post.setdefault(term, []).append((i, tf))
        self.postings = {t: (np.array([d for d, _ in v]), np.array([f for _, f in v], dtype=np.float32)) for t, v in post.items()}
        self._idf = {t: math.log(1 + (self.n - len(v[0]) + 0.5) / (len(v[0]) + 0.5)) for t, v in self.postings.items()}

    def idf(self, term: str) -> float:
        return self._idf.get(term, 0.0)

    def scores(self, q_tokens: list[str]) -> np.ndarray:
        s = np.zeros(self.n, dtype=np.float32)
        for term in set(q_tokens):
            if term not in self.postings:
                continue
            docs, tf = self.postings[term]
            norm = self.k1 * (1 - self.b + self.b * self.doc_len[docs] / max(self.avgdl, 1e-9))
            s[docs] += self.idf(term) * tf * (self.k1 + 1) / (tf + norm)
        return s

    def top(self, q_tokens: list[str], k: int) -> list[tuple[int, float]]:
        s = self.scores(q_tokens)
        if not s.any():
            return []
        idx = np.argsort(-s)[:k]
        return [(int(i), float(s[i])) for i in idx if s[i] > 0]

    def coverage(self, q_tokens: list[str], doc_idx: int) -> float:
        """Fraction of the query's idf mass that appears in the document. 0..1.
        Embedder-independent, so it transfers across models as an evidence signal."""
        qs = set(q_tokens)
        # A query term that appears nowhere in the corpus is the strongest sign the corpus cannot
        # answer the question, so it gets the *maximum* idf and counts as uncovered (it must not
        # silently drop out of the denominator).
        unseen = math.log(1 + (self.n + 0.5) / 0.5)
        w = {t: self._idf.get(t, unseen) for t in qs}
        total = sum(w.values())
        if total <= 0:
            return 0.0
        return sum(w[t] for t in qs if t in self.doc_terms[doc_idx]) / total
