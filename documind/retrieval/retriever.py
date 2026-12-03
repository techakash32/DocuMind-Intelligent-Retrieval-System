"""Multi-channel retrieval with per-channel attribution.

Channels
--------
bm25    keyword match over chunk text (image chunks contribute alt text + caption + OCR)
dense   text-embedding cosine over the same text
clip    CLIP text->image similarity over the raw pixels of image chunks

Every hit remembers the rank/score each channel gave it, which is what lets the
evaluation answer "which modality contributed more, per query type".
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from documind.index import HybridIndex
from documind.retrieval.fusion import minmax_fusion, rrf
from documind.schema import Chunk
from documind.text import tokenize

import re

ALL_CHANNELS = ("bm25", "dense", "clip")


def is_visual_query(query: str, lexicon) -> bool:
    """Pre-registered, keyword-based visual-intent test (lexicon fixed in the pre-registration).
    Limitation: queries about a chart that never say 'chart' are routed as text."""
    return any(w in set(lexicon) for w in re.findall(r"[a-z]+", query.lower()))


@dataclass
class Hit:
    idx: int
    chunk: Chunk
    score: float
    channel_ranks: dict[str, int] = field(default_factory=dict)
    channel_scores: dict[str, float] = field(default_factory=dict)


@dataclass
class RetrievalResult:
    query: str
    hits: list[Hit]  # fused ranking, best first
    channel_lists: dict[str, list[tuple[int, float]]]  # raw per-channel rankings
    features: dict[str, float]  # evidence-strength signals for the abstention gate


@dataclass
class RetrieverConfig:
    channels: tuple[str, ...] = ALL_CHANNELS
    fusion: str = "rrf"  # rrf | minmax
    rrf_k: int = 60
    weights: dict[str, float] = field(default_factory=dict)
    channel_k: int = 50
    router: dict = field(default_factory=dict)  # fusion="router": {"visual": {weights}, "text": {weights}, "lexicon": [...]}

    def to_json(self) -> dict:
        return {"channels": list(self.channels), "fusion": self.fusion, "rrf_k": self.rrf_k, "weights": self.weights, "channel_k": self.channel_k, "router": self.router}

    @classmethod
    def from_json(cls, d: dict) -> "RetrieverConfig":
        return cls(tuple(d.get("channels", ALL_CHANNELS)), d.get("fusion", "rrf"), d.get("rrf_k", 60), d.get("weights", {}), d.get("channel_k", 50), d.get("router", {}))

    def label(self) -> str:
        if self.fusion == "router":
            return f"router(k={self.rrf_k})"
        w = ",".join(f"{k}={v:g}" for k, v in sorted(self.weights.items()))
        return f"{self.fusion}[{'+'.join(self.channels)}]" + (f"({w})" if w else "")


class Retriever:
    def __init__(self, index: HybridIndex, text_embedder, clip_embedder=None, config: RetrieverConfig | None = None):
        self.index = index
        self.text_embedder = text_embedder
        self.clip_embedder = clip_embedder
        self.config = config or RetrieverConfig()
        self._tq: dict[str, np.ndarray] = {}
        self._cq: dict[str, np.ndarray] = {}

    def with_config(self, config: RetrieverConfig) -> "Retriever":
        r = Retriever(self.index, self.text_embedder, self.clip_embedder, config)
        r._tq, r._cq = self._tq, self._cq  # share query-embedding caches across configs
        return r

    # ------------------------------------------------------------------ channels
    def _qtext(self, q: str) -> np.ndarray:
        if q not in self._tq:
            enc = getattr(self.text_embedder, "encode_query", self.text_embedder.encode)
            self._tq[q] = enc([q])[0]
        return self._tq[q]

    def _qclip(self, q: str) -> np.ndarray:
        if q not in self._cq:
            self._cq[q] = self.clip_embedder.encode_text([q])[0]
        return self._cq[q]

    def channel_search(self, query: str, channel: str, k: int) -> list[tuple[int, float]]:
        ix = self.index
        if channel == "bm25":
            return ix.bm25.top(tokenize(query), k)
        if channel == "dense":
            if not len(ix.chunks):
                return []
            sims = ix.text_vecs @ self._qtext(query)
            top = np.argsort(-sims)[:k]
            return [(int(i), float(sims[i])) for i in top]
        if channel == "clip":
            if not (ix.has_clip and self.clip_embedder is not None):
                return []
            sims = ix.clip_vecs @ self._qclip(query)
            top = np.argsort(-sims)[:k]
            return [(int(ix.image_idx[i]), float(sims[i])) for i in top]
        raise ValueError(f"unknown channel {channel!r}")

    # -------------------------------------------------------------------- retrieve
    def retrieve(self, query: str, depth: int = 30) -> RetrievalResult:
        cfg, ix = self.config, self.index
        lists = {ch: self.channel_search(query, ch, cfg.channel_k) for ch in cfg.channels}
        if cfg.fusion == "rrf":
            fused = rrf({c: [i for i, _ in v] for c, v in lists.items()}, cfg.rrf_k, cfg.weights)
        elif cfg.fusion == "minmax":
            fused = minmax_fusion(lists, cfg.weights)
        elif cfg.fusion == "router":
            w = cfg.router["visual"] if is_visual_query(query, cfg.router["lexicon"]) else cfg.router["text"]
            fused = rrf({c: [i for i, _ in v] for c, v in lists.items()}, cfg.rrf_k, w)
        else:
            raise ValueError(f"unknown fusion {cfg.fusion!r}")

        ranks = {c: {i: r for r, (i, _) in enumerate(v, 1)} for c, v in lists.items()}
        scores = {c: dict(v) for c, v in lists.items()}
        hits = [
            Hit(
                i, ix.chunks[i], s,
                {c: ranks[c][i] for c in lists if i in ranks[c]},
                {c: scores[c][i] for c in lists if i in scores[c]},
            )
            for i, s in fused[:depth]
        ]
        return RetrievalResult(query, hits, lists, self._features(query, hits, lists))

    # -------------------------------------------------------------------- features
    def _features(self, query: str, hits: list[Hit], lists: dict) -> dict[str, float]:
        q = tokenize(query)
        f = {"dense_top1": 0.0, "coverage_top1": 0.0, "coverage_max3": 0.0, "clip_top1": 0.0, "agree": 0.0}
        if lists.get("dense"):
            f["dense_top1"] = lists["dense"][0][1]
        if lists.get("clip"):
            f["clip_top1"] = lists["clip"][0][1]
        if hits:
            cov = [self.index.bm25.coverage(q, h.idx) for h in hits[:3]]
            f["coverage_top1"], f["coverage_max3"] = cov[0], max(cov)
            f["agree"] = float(sum(1 for c in ("bm25", "dense", "clip") if hits[0].channel_ranks.get(c, 99) <= 5))
        return f
