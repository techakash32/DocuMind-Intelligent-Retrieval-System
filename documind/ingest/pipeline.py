"""Parse -> describe images -> chunk -> embed -> index."""
from __future__ import annotations

from pathlib import Path

from documind.embedding import make_clip_embedder, make_text_embedder
from documind.index import HybridIndex
from documind.ingest.chunking import chunk_document
from documind.ingest.parsers import parse_corpus
from documind.ingest.vision import describe_images


def build_index(
    docs,
    strategy: str,
    text_embedder,
    clip_embedder=None,
    vision_results: dict | None = None,
    size: int = 800,
    overlap: int = 120,
    meta: dict | None = None,
    use_alt: bool = True,
) -> HybridIndex:
    """Build an index from already-parsed docs. Parsing and vision are separated out so the
    ablations can reuse them across chunking strategies."""
    chunks = []
    for d in docs:
        chunks.extend(chunk_document(d, strategy, vision_results, text_embedder, size, overlap, use_alt))
    m = dict(meta or {})
    m.update(strategy=strategy, chunk_size=size, chunk_overlap=overlap, use_alt=use_alt)
    return HybridIndex.build(chunks, {d.doc_id: d.text for d in docs}, text_embedder, clip_embedder, m)


def ingest_path(
    path: Path,
    index_dir: Path,
    strategy: str = "layout",
    text_kind: str = "st",
    text_model: str | None = None,
    clip_kind: str = "clip",
    clip_model: str | None = None,
    vision_backend=None,
    size: int = 800,
    overlap: int = 120,
    log=print,
    embed_cache: Path | None = None,
) -> HybridIndex:
    index_dir = Path(index_dir)
    docs = parse_corpus(path, image_dir=index_dir / "images")
    if not docs:
        raise SystemExit(f"No supported files found under {path}")
    n_img = sum(1 for d in docs for b in d.blocks if b.type == "image")
    log(f"Parsed {len(docs)} document(s), {n_img} image(s).")
    vision = {}
    if vision_backend is not None and n_img:
        log(f"Describing images with {vision_backend.name} ...")
        vision = describe_images(docs, vision_backend, lambda i, n, p: log(f"  [{i}/{n}] {Path(p).name}"))
    te = make_text_embedder(text_kind, text_model)
    if embed_cache is not None:
        from documind.embedding import CachedEmbedder

        te = CachedEmbedder(te, embed_cache)  # re-index only embeds chunks it has not seen before
    # CLIP only embeds image chunks; for a text-only library loading its ~600 MB model is wasted time (and is skipped at query time too).
    if not n_img:
        clip_kind = "none"
    ce = make_clip_embedder(clip_kind, clip_model)
    meta = {
        "text_kind": text_kind, "text_model": text_model, "clip_kind": clip_kind, "clip_model": clip_model,
        "vision": getattr(vision_backend, "name", "none"), "source": str(path),
    }
    log(f"Chunking ({strategy}), embedding, indexing ...")
    index = build_index(docs, strategy, te, ce, vision, size, overlap, meta)
    index.save(index_dir)
    if embed_cache is not None:
        te.save()
    log(f"Indexed {len(index.chunks)} chunk(s) ({index.meta['n_images']} image) -> {index_dir}")
    return index


def embedders_from_meta(meta: dict):
    te = make_text_embedder(meta.get("text_kind", "st"), meta.get("text_model"))
    ce = make_clip_embedder(meta.get("clip_kind", "none"), meta.get("clip_model"))
    return te, ce
