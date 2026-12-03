"""Evaluation metrics.

Retrieval is scored at the *chunk* level against span-based gold evidence (chunker
independent) and, for contrast, at the *document* level, which is what a naive
"did we retrieve the right file" check measures and which hides chunking failures.

Answer scoring is deterministic and rule-based (grouped alternatives, word-boundary
matching, numeric-aware) so runs are repeatable and free. It is deliberately strict for
extractive/numeric answers. Its known weaknesses (it cannot judge free-form reasoning
quality) are listed in EVAL.md.
"""
from __future__ import annotations

import math
import re

import numpy as np

from documind.evaluation.benchmark import EvidenceResolver
from documind.guardrail import strip_citations
from documind.text import norm_text


# ------------------------------------------------------------------------- token matching
def _pattern(token: str) -> re.Pattern:
    t = re.escape(norm_text(token))
    # boundaries: not inside a longer alnum token, not the tail of a decimal ("0.12" must not match "12"),
    # and not the head of a longer decimal ("1.25" must not match "1.2")
    return re.compile(r"(?<![a-z0-9])(?<![0-9][.])" + t + r"(?![a-z0-9])(?![.][0-9])")


def token_positions(text_norm: str, token: str) -> list[int]:
    return [m.start() for m in _pattern(token).finditer(text_norm)]


def token_match(text_norm: str, token: str) -> bool:
    return _pattern(token).search(text_norm) is not None


def _adjacent_on_a_line(text: str, label: str, value: str, max_between: int = 2) -> bool:
    for line in text.splitlines():
        n = norm_text(line)
        for lp in _pattern(label).finditer(n):
            for vp in _pattern(value).finditer(n):
                lo, hi = (lp, vp) if lp.start() <= vp.start() else (vp, lp)
                if hi.start() >= lo.end() and len(n[lo.end():hi.start()].split()) <= max_between:
                    return True
    return False


def needs_satisfied(text: str, needs: list, window: int = 40, strict: bool = False) -> bool:
    """Every need must be present. A need is a string, or a [label, value] pair.

    loose  (default): label and value within ``window`` characters. Trivially true for short extractions
                      (a whole chart's OCR can be < 40 chars), so it measures proximity, not binding.
    strict=True:      label and value ADJACENT ON ONE LINE (<= 2 tokens apart). This is the criterion that
                      matches "a text-only reader can tell which value belongs to which label"; use it for
                      the V1 label and the vision ablation's binding metric."""
    t = norm_text(text)
    for need in needs:
        if isinstance(need, str):
            if not token_match(t, need):
                return False
        elif strict:
            if not _adjacent_on_a_line(text, need[0], need[1]):
                return False
        else:
            pa, pb = token_positions(t, need[0]), token_positions(t, need[1])
            if not any(abs(x - y) <= window for x in pa for y in pb):
                return False
    return True


# ------------------------------------------------------------------------- answer scoring
def match_groups(answer: str, groups: list[list[str]]) -> tuple[int, int]:
    """(# groups matched, total). A group is a list of acceptable alternatives."""
    a = norm_text(strip_citations(answer))
    got = sum(1 for g in groups if any(token_match(a, alt) for alt in g))
    return got, len(groups)


def score_answer(answer: str, spec: dict | None) -> dict:
    """Deterministic correctness for an *answered* (non-abstained) response."""
    if not spec:
        return {"correct": False, "matched": 0, "total": 0}
    if spec["kind"] == "groups":
        got, tot = match_groups(answer, spec["groups"])
        a = norm_text(strip_citations(answer))
        picked_forbidden = any(token_match(a, f) for f in spec.get("forbid", []))  # e.g. the conflicting prose value
        return {"correct": got == tot and not picked_forbidden, "matched": got, "total": tot, "picked_forbidden": picked_forbidden}
    if spec["kind"] == "ambiguous":
        cands = spec["candidates"]
        a = norm_text(strip_citations(answer))
        names = sum(token_match(a, c["name"]) for c in cands)
        vals = sum(1 for c in cands if match_groups(answer, c["groups"])[0] == len(c["groups"]))
        clarifies = "?" in answer
        ok = names >= 2 and (vals == len(cands) or clarifies)
        return {"correct": ok, "matched": vals, "total": len(cands)}
    raise ValueError(f"unknown answer spec kind {spec['kind']!r}")


# ------------------------------------------------------------------------ retrieval metrics
def retrieval_metrics(ranked: list, items: list[dict], res: EvidenceResolver, k: int) -> dict:
    """``ranked``: chunks in rank order. Metrics for the top-k."""
    top = ranked[:k]
    rel = [res.relevant_chunk(c, items) for c in top]
    covered = res.covered_items(top, items)
    first = next((i + 1 for i, f in enumerate(rel) if f), None)
    dcg = sum(1 / math.log2(i + 2) for i, f in enumerate(rel) if f)
    idcg = sum(1 / math.log2(i + 2) for i in range(min(k, len(items))))
    return {
        "hit": bool(covered),
        "complete": len(covered) == len(items),
        "evidence_recall": len(covered) / len(items),
        "precision": sum(rel) / k,
        "mrr": (1 / first) if first else 0.0,
        "ndcg": dcg / idcg if idcg else 0.0,
        "doc_hit": res.doc_hit(top, items),
    }


def citation_metrics(cited: list, items: list[dict], res: EvidenceResolver) -> dict:
    """Citation precision = share of cited chunks that carry gold evidence; recall = share of
    gold items covered by cited chunks. ``correct`` needs full recall and precision >= 0.5."""
    if not cited:
        return {"precision": 0.0, "recall": 0.0, "correct": False, "n_cited": 0}
    prec = sum(res.relevant_chunk(c, items) for c in cited) / len(cited)
    rec = len(res.covered_items(cited, items)) / len(items) if items else 0.0
    return {"precision": prec, "recall": rec, "correct": rec == 1.0 and prec >= 0.5, "n_cited": len(cited)}


# --------------------------------------------------------------------------- statistics
def bootstrap_ci(values, n: int = 2000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float, float]:
    """(mean, lo, hi) percentile bootstrap. With ~100 queries per cell CIs are wide; report
    them so differences that are within noise are not presented as wins."""
    v = np.asarray(list(values), dtype=float)
    if len(v) == 0:
        return (float("nan"),) * 3
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), size=(n, len(v)))].mean(axis=1)
    return float(v.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_bootstrap_diff(a, b, n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Mean(a-b) with 95% CI over the *same* queries. If the CI includes 0, the difference
    between two systems is not distinguishable from noise on this benchmark."""
    d = np.asarray(list(a), dtype=float) - np.asarray(list(b), dtype=float)
    return bootstrap_ci(d, n=n, seed=seed)
