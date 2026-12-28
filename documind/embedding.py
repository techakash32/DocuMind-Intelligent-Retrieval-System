"""Embedders. All return L2-normalised float32 arrays so cosine similarity is a dot product.

SentenceTransformerEmbedder   real text embeddings (default all-MiniLM-L6-v2)
ClipEmbedder                  real CLIP: text and images share one space (clip-ViT-B-32)
HashEmbedder / StubClipEmbedder
                              deterministic offline stand-ins used by the unit tests and
                              the smoke run. They are NOT meaningful retrieval models and
                              every report generated with them is stamped accordingly.
"""
from __future__ import annotations

import zlib
from functools import lru_cache
from pathlib import Path

import numpy as np

from documind.text import tokenize


def _l2(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return (x / np.maximum(n, 1e-12)).astype(np.float32)


class HashEmbedder:
    """Hashing-trick bag of unigrams + bigrams. Lexical, deterministic, dependency-free."""

    is_stub = True

    def __init__(self, dim: int = 512):
        self.dim = dim
        self.name = f"hash-{dim}"

    def encode_query(self, texts, batch_size: int = 64) -> np.ndarray:
        return self.encode(texts, batch_size)

    def encode(self, texts, batch_size: int = 64) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            toks = tokenize(t)
            feats = toks + [a + "_" + b for a, b in zip(toks, toks[1:])]
            for f in feats:
                h = zlib.crc32(f.encode())
                out[i, h % self.dim] += 1.0 if (zlib.crc32(b"s" + f.encode()) & 1) else -1.0
        return _l2(out)


class SentenceTransformerEmbedder:
    is_stub = False

    BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer

        from documind.models_lock import revision_for

        self.revision = revision_for(model_name)  # None until `documind lock-models` has been run
        self.model = SentenceTransformer(model_name, revision=self.revision)
        self.name = model_name
        self.dim = self.model.get_sentence_embedding_dimension()
        # BGE retrieval models expect an instruction on the *query* side only
        self.query_prefix = self.BGE_QUERY_PREFIX if "bge" in model_name.lower() and "-en" in model_name.lower() else ""

    def encode(self, texts, batch_size: int = 32) -> np.ndarray:
        v = self.model.encode(list(texts), batch_size=batch_size, normalize_embeddings=True, show_progress_bar=len(texts) > 256)
        return np.asarray(v, dtype=np.float32)

    def encode_query(self, texts, batch_size: int = 32) -> np.ndarray:
        return self.encode([self.query_prefix + t for t in texts], batch_size)


class ClipEmbedder:
    """CLIP via sentence-transformers: ``encode_text`` and ``encode_images`` share a space."""

    is_stub = False

    def __init__(self, model_name: str = "clip-ViT-B-32"):
        from sentence_transformers import SentenceTransformer

        from documind.models_lock import revision_for

        self.revision = revision_for(model_name)
        self.model = SentenceTransformer(model_name, revision=self.revision)
        self.name = model_name
        self.dim = self.model.get_sentence_embedding_dimension()

    def encode_text(self, texts, batch_size: int = 32) -> np.ndarray:
        v = self.model.encode(list(texts), batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(v, dtype=np.float32)

    def encode_images(self, paths, batch_size: int = 16) -> np.ndarray:
        from PIL import Image

        imgs = [Image.open(p).convert("RGB") for p in paths]
        v = self.model.encode(imgs, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=len(imgs) > 32)
        return np.asarray(v, dtype=np.float32)


class OpenClipEmbedder:
    """open_clip ViT-B-32 (laion2b_s34b_b79k by default). Same interface as ClipEmbedder.
    Written against open_clip's documented API; not exercised in the offline build environment."""

    is_stub = False

    def __init__(self, model_name: str = "ViT-B-32", pretrained: str = "laion2b_s34b_b79k"):
        import open_clip
        import torch

        self._torch = torch
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
        self.model.eval()
        self.tokenizer = open_clip.get_tokenizer(model_name)
        self.name = f"open_clip:{model_name}:{pretrained}"
        self.dim = self.model.visual.output_dim

    def encode_text(self, texts, batch_size: int = 64) -> np.ndarray:
        out = []
        with self._torch.no_grad():
            for i in range(0, len(texts), batch_size):
                f = self.model.encode_text(self.tokenizer(list(texts[i : i + batch_size])))
                out.append(f.float().cpu().numpy())
        return _l2(np.concatenate(out))

    def encode_images(self, paths, batch_size: int = 16) -> np.ndarray:
        from PIL import Image

        out = []
        with self._torch.no_grad():
            for i in range(0, len(paths), batch_size):
                batch = self._torch.stack([self.preprocess(Image.open(p).convert("RGB")) for p in paths[i : i + batch_size]])
                out.append(self.model.encode_image(batch).float().cpu().numpy())
        return _l2(np.concatenate(out))


class StubClipEmbedder:
    """Offline CLIP stand-in. Embeds an image from a sidecar ``<image>.desc.txt`` holding a
    *coarse* description ("bar chart of revenue by region"), mimicking what real CLIP can see
    (layout / genre) and what it cannot (exact numbers, quarter labels)."""

    is_stub = True

    def __init__(self, dim: int = 512):
        self._h = HashEmbedder(dim)
        self.dim = dim
        self.name = f"stub-clip-{dim}"

    def encode_text(self, texts, batch_size: int = 32) -> np.ndarray:
        return self._h.encode(texts)

    def encode_images(self, paths, batch_size: int = 16) -> np.ndarray:
        descs = []
        for p in paths:
            side = Path(str(p) + ".desc.txt")
            descs.append(side.read_text(encoding="utf-8") if side.exists() else Path(p).stem)
        return self._h.encode(descs)


@lru_cache(maxsize=4)  # models load once per process: re-indexing and chat share them instead of reloading from disk
def make_text_embedder(kind: str, model: str | None = None):
    if kind == "hash":
        return HashEmbedder()
    if kind in ("st", "sentence-transformers"):
        return SentenceTransformerEmbedder(model or "all-MiniLM-L6-v2")
    raise ValueError(f"unknown text embedder {kind!r} (use 'st' or 'hash')")


@lru_cache(maxsize=4)
def make_clip_embedder(kind: str, model: str | None = None):
    if kind == "none":
        return None
    if kind == "stub":
        return StubClipEmbedder()
    if kind == "clip":
        return ClipEmbedder(model or "clip-ViT-B-32")
    if kind == "openclip":
        return OpenClipEmbedder()
    raise ValueError(f"unknown clip embedder {kind!r} (use 'clip', 'openclip', 'stub' or 'none')")


class CachedEmbedder:
    """Wraps a text embedder with an on-disk cache keyed by chunk text, so re-indexing after an upload only embeds NEW chunks.
    Query encoding is passed straight through. The cache is tied to the embedder name: a different model starts a fresh cache."""

    def __init__(self, inner, path):
        import hashlib

        self._inner, self._path, self._hash = inner, Path(path), hashlib.sha1
        self._store: dict[str, np.ndarray] = {}
        self._dirty = False
        try:
            if self._path.exists():
                z = np.load(self._path, allow_pickle=False)
                if str(z["name"]) == str(getattr(inner, "name", "")):
                    self._store = dict(zip([str(k) for k in z["keys"]], z["vecs"]))
        except Exception:  # noqa: BLE001  (corrupt cache: just rebuild it)
            self._store = {}

    def __getattr__(self, item):
        return getattr(self._inner, item)

    def encode_query(self, texts, batch_size: int = 32):
        return self._inner.encode_query(texts, batch_size)

    def encode(self, texts, batch_size: int = 32):
        texts = list(texts)
        keys = [self._hash(t.encode("utf-8", "ignore")).hexdigest() for t in texts]
        missing = [i for i, k in enumerate(keys) if k not in self._store]
        if missing:
            new = self._inner.encode([texts[i] for i in missing], batch_size)
            for i, v in zip(missing, new):
                self._store[keys[i]] = np.asarray(v, dtype=np.float32)
            self._dirty = True
        if not texts:
            return self._inner.encode([], batch_size)
        return np.stack([self._store[k] for k in keys]).astype(np.float32)

    def save(self):
        if not self._dirty or not self._store:
            return
        keys = list(self._store)
        tmp = self._path.with_name(self._path.name + ".tmp.npz")
        np.savez(tmp, name=np.array(str(getattr(self._inner, "name", ""))), keys=np.array(keys), vecs=np.stack([self._store[k] for k in keys]))
        tmp.replace(self._path)
        self._dirty = False
