"""In-process multimodal index: BM25 + dense text vectors + CLIP image vectors."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from documind.retrieval.bm25 import BM25
from documind.schema import Chunk
from documind.text import tokenize


class HybridIndex:
    def __init__(self, chunks: list[Chunk], text_vecs: np.ndarray, clip_vecs: np.ndarray | None, docs: dict[str, str], meta: dict):
        self.chunks = chunks
        self.text_vecs = text_vecs
        self.clip_vecs = clip_vecs
        self.docs = docs  # doc_id -> canonical text (needed to resolve evaluation spans)
        self.meta = meta
        self.bm25 = BM25([tokenize(c.text) for c in chunks])
        self.image_idx = np.array([i for i, c in enumerate(chunks) if c.modality == "image"], dtype=int)
        if clip_vecs is not None and len(clip_vecs) != len(self.image_idx):
            raise ValueError("clip_vecs rows must align with image chunks")

    @property
    def has_clip(self) -> bool:
        return self.clip_vecs is not None and len(self.image_idx) > 0

    @classmethod
    def build(cls, chunks, docs, text_embedder, clip_embedder=None, meta: dict | None = None) -> "HybridIndex":
        text_vecs = text_embedder.encode([c.text for c in chunks]) if chunks else np.zeros((0, 1), np.float32)
        clip_vecs = None
        imgs = [c for c in chunks if c.modality == "image"]
        if clip_embedder is not None and imgs:
            clip_vecs = clip_embedder.encode_images([c.image_path for c in imgs])
        m = dict(meta or {})
        m.update(
            text_embedder=text_embedder.name,
            text_embedder_stub=bool(getattr(text_embedder, "is_stub", False)),
            clip_embedder=getattr(clip_embedder, "name", None),
            clip_embedder_stub=bool(getattr(clip_embedder, "is_stub", False)),
            n_chunks=len(chunks),
            n_images=len(imgs),
        )
        return cls(chunks, text_vecs, clip_vecs, docs, m)

    # ---------------------------------------------------------------- persistence
    def save(self, directory: str | Path) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        with (d / "chunks.jsonl").open("w", encoding="utf-8") as f:
            for c in self.chunks:
                f.write(json.dumps(c.to_json(), ensure_ascii=False) + "\n")
        (d / "docs.json").write_text(json.dumps(self.docs, ensure_ascii=False), encoding="utf-8")
        np.save(d / "text_vecs.npy", self.text_vecs)
        if self.clip_vecs is not None:
            np.save(d / "clip_vecs.npy", self.clip_vecs)
        (d / "meta.json").write_text(json.dumps(self.meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, directory: str | Path) -> "HybridIndex":
        d = Path(directory)
        if not (d / "meta.json").exists():
            raise FileNotFoundError(f"No index found in {d}. Run `python -m documind ingest` first.")
        chunks = [Chunk.from_json(json.loads(ln)) for ln in (d / "chunks.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
        clip = np.load(d / "clip_vecs.npy") if (d / "clip_vecs.npy").exists() else None
        return cls(
            chunks,
            np.load(d / "text_vecs.npy"),
            clip,
            json.loads((d / "docs.json").read_text(encoding="utf-8")),
            json.loads((d / "meta.json").read_text(encoding="utf-8")),
        )
