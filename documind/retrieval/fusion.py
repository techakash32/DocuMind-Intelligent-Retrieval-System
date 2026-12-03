"""Rank fusion across retrieval channels."""
from __future__ import annotations


def rrf(
    rankings: dict[str, list[int]],
    k: int = 60,
    weights: dict[str, float] | None = None,
) -> list[tuple[int, float]]:
    """Reciprocal Rank Fusion. Each channel contributes w / (k + rank). Rank-based, so no
    score calibration is needed between BM25, cosine and CLIP similarities."""
    scores: dict[int, float] = {}
    for ch, ids in rankings.items():
        w = (weights or {}).get(ch, 1.0)
        for rank, i in enumerate(ids, start=1):
            scores[i] = scores.get(i, 0.0) + w / (k + rank)
    return sorted(scores.items(), key=lambda t: (-t[1], t[0]))


def minmax_fusion(
    scored: dict[str, list[tuple[int, float]]],
    weights: dict[str, float] | None = None,
) -> list[tuple[int, float]]:
    """Weighted sum of per-channel min-max normalised scores (score-based alternative to RRF)."""
    total: dict[int, float] = {}
    for ch, items in scored.items():
        if not items:
            continue
        vals = [s for _, s in items]
        lo, hi = min(vals), max(vals)
        w = (weights or {}).get(ch, 1.0)
        for i, s in items:
            total[i] = total.get(i, 0.0) + w * ((s - lo) / (hi - lo) if hi > lo else 1.0)
    return sorted(total.items(), key=lambda t: (-t[1], t[0]))
