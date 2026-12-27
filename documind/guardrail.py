"""Abstention guardrail: refuse to answer when retrieved evidence is insufficient.

Three layers, cheapest first:

1. **Evidence gate (pre-generation).** A tiny logistic model over embedder-independent
   retrieval signals (idf-weighted query-term coverage, dense/CLIP top-1 similarity,
   channel agreement). Uncalibrated it falls back to a conservative coverage rule; run
   ``documind eval calibrate-gate`` to fit it on the dev split and save ``gate.json``.
2. **Model-side abstention.** The prompt tells the LLM to reply INSUFFICIENT_EVIDENCE.
3. **Post-hoc check.** Numbers / identifiers in the answer that appear nowhere in the
   context (or question) are flagged as unsupported; in strict mode they force abstention.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from documind.text import norm_text

FEATURES = ["dense_top1", "coverage_top1", "coverage_max3", "clip_top1", "agree"]
DEFAULT_MIN_COVERAGE = 0.34  # uncalibrated fallback: >= ~1/3 of the query's idf mass must be present
# Uncalibrated gate, semantic route: paraphrased / reasoning questions ("which quarter had the highest revenue?")
# share few words with the chunk, so lexical coverage is low even though the right chunk was retrieved.
# A strong dense cosine (MiniLM-class embedder) also counts as evidence; the LLM's own INSUFFICIENT_EVIDENCE
# check and the post-hoc number check still catch wrong answers downstream.
DENSE_PASS = 0.35


@dataclass
class GateDecision:
    abstain: bool
    score: float
    reason: str = ""


@dataclass
class EvidenceGate:
    weights: list[float] = field(default_factory=list)
    bias: float = 0.0
    mean: list[float] = field(default_factory=list)
    std: list[float] = field(default_factory=list)
    threshold: float = 0.5
    fitted: bool = False
    info: dict = field(default_factory=dict)

    @classmethod
    def permissive(cls) -> "EvidenceGate":
        """A gate that never abstains (probability ~1, threshold 0). Used by the canary so format checks do not depend on gate calibration."""
        n = len(FEATURES)
        return cls([0.0] * n, 10.0, [0.0] * n, [1.0] * n, 0.0, True, {"permissive": True})

    def _vec(self, feats: dict[str, float]) -> np.ndarray:
        return np.array([feats.get(k, 0.0) for k in FEATURES], dtype=np.float64)

    def prob_answerable(self, feats: dict[str, float]) -> float:
        if not self.fitted:
            cov = float(feats.get("coverage_max3", 0.0))
            dense = float(feats.get("dense_top1", 0.0))
            sem = DEFAULT_MIN_COVERAGE * dense / DENSE_PASS if dense >= DENSE_PASS else 0.0
            return max(cov, min(sem, 1.0))
        x = (self._vec(feats) - np.array(self.mean)) / np.array(self.std)
        return float(1 / (1 + np.exp(-(x @ np.array(self.weights) + self.bias))))

    def decide(self, feats: dict[str, float]) -> GateDecision:
        p = self.prob_answerable(feats)
        thr = self.threshold if self.fitted else DEFAULT_MIN_COVERAGE
        if p < thr:
            return GateDecision(True, p, f"evidence score {p:.2f} below threshold {thr:.2f}")
        return GateDecision(False, p)

    # -------------------------------------------------------------- calibration
    @classmethod
    def fit(cls, X: list[dict[str, float]], y: list[int], l2: float = 1e-2, iters: int = 3000, lr: float = 0.1) -> "EvidenceGate":
        """Logistic regression (numpy, L2) on answerable(1)/unanswerable(0). The decision
        threshold maximises balanced accuracy on the data it is fitted on, so fit on the dev
        split and report on the held-out test split."""
        A = np.array([[f.get(k, 0.0) for k in FEATURES] for f in X], dtype=np.float64)
        t = np.array(y, dtype=np.float64)
        mean, std = A.mean(0), A.std(0)
        std[std < 1e-9] = 1.0
        Z = (A - mean) / std
        w, b = np.zeros(Z.shape[1]), 0.0
        pos_w = 0.5 / max(t.mean(), 1e-9)
        neg_w = 0.5 / max(1 - t.mean(), 1e-9)
        sw = np.where(t == 1, pos_w, neg_w)  # class-balanced
        for _ in range(iters):
            p = 1 / (1 + np.exp(-(Z @ w + b)))
            g = (p - t) * sw
            w -= lr * (Z.T @ g / len(t) + l2 * w)
            b -= lr * g.mean()
        p = 1 / (1 + np.exp(-(Z @ w + b)))
        best_thr, best_bacc = 0.5, -1.0
        for thr in np.unique(np.round(p, 4)):
            pred = p >= thr
            tpr = (pred & (t == 1)).sum() / max((t == 1).sum(), 1)
            tnr = (~pred & (t == 0)).sum() / max((t == 0).sum(), 1)
            if (tpr + tnr) / 2 > best_bacc:
                best_bacc, best_thr = (tpr + tnr) / 2, float(thr)
        return cls(w.tolist(), float(b), mean.tolist(), std.tolist(), best_thr, True, {"n": len(y), "balanced_acc_fit": round(best_bacc, 4)})

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.__dict__, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path | None) -> "EvidenceGate":
        if path and Path(path).exists():
            return cls(**json.loads(Path(path).read_text(encoding="utf-8")))
        return cls()


# ------------------------------------------------------------------ post-hoc support check
_CITE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
_NUM = re.compile(r"(?<![\w.])\d+(?:[.,]\d+)*(?![\w])")
_ID = re.compile(r"\b[A-Za-z]+(?:-[A-Za-z0-9]+)+\b|\b[A-Z]{2,}\d+\b")


def strip_citations(text: str) -> str:
    return _CITE.sub("", text)


def parse_citations(text: str) -> list[int]:
    out: list[int] = []
    for m in _CITE.finditer(text):
        out.extend(int(x) for x in re.split(r"\s*,\s*", m.group(1)))
    return out


def unsupported_tokens(answer: str, context: str, question: str = "", allow: list[str] | None = None) -> list[str]:
    """Numbers and ID-like tokens present in the answer but absent from context/question."""
    body = norm_text(strip_citations(answer))
    ref = norm_text(context + " " + question + " " + " ".join(allow or []))
    bad = []
    for tok in _NUM.findall(body) + [t.lower() for t in _ID.findall(strip_citations(answer))]:
        t = norm_text(tok).rstrip(".")
        if t and t not in ref:
            bad.append(t)
    return sorted(set(bad))


def post_check(answer: str, context_chunks: list) -> dict:
    nums = parse_citations(answer)
    dangling = [n for n in nums if n < 1 or n > len(context_chunks)]
    ctx = " ".join(c.text for c in context_chunks)
    return {
        "has_citation": bool(nums),
        "dangling_citations": dangling,
        "unsupported": unsupported_tokens(answer, ctx),
    }
