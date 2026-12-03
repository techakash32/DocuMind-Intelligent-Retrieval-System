"""Chunking strategies, compared in the chunking ablation.

fixed    sliding character window, ignores structure (the baseline most tutorials ship)
semantic splits where adjacent-sentence embedding similarity drops
layout   respects headings / tables / paragraphs, keeps tables whole (or repeats the
         header row when they must be split) and prefixes each chunk with its
         heading path

All strategies emit identical *image* chunks, so the ablation isolates the effect
of text chunking.
"""
from __future__ import annotations

import numpy as np

from documind.schema import Block, Chunk, ParsedDoc, Span
from documind.text import sentence_spans

STRATEGIES = ("fixed", "semantic", "layout")


def _cid(doc: ParsedDoc, strategy: str, i: int) -> str:
    return f"{doc.doc_id}::{strategy}::{i}"


# --------------------------------------------------------------------------- fixed
def fixed_chunks(doc: ParsedDoc, size: int = 800, overlap: int = 120) -> list[Chunk]:
    text, n = doc.text, len(doc.text)
    out: list[Chunk] = []
    i = 0
    while i < n:
        j = min(i + size, n)
        if j < n:  # snap the cut back to whitespace so words stay intact
            k = text.rfind(" ", i + int(size * 0.8), j)
            if k > i:
                j = k
        body = text[i:j].strip()
        if body:
            out.append(Chunk(_cid(doc, "fixed", len(out)), doc.doc_id, "text", body, body, "fixed", spans=[(i, j)]))
        if j >= n:
            break
        nxt = max(j - overlap, i + 1)
        while nxt < n and not text[nxt - 1].isspace():
            nxt += 1
        i = nxt
    return out


# ------------------------------------------------------------------------ semantic
def semantic_chunks(
    doc: ParsedDoc,
    embedder,
    max_chars: int = 1000,
    min_chars: int = 200,
    z: float = 0.75,
) -> list[Chunk]:
    """Split at points where cosine similarity between adjacent sentences falls more than
    ``z`` standard deviations below the document mean (or when ``max_chars`` is reached)."""
    spans = sentence_spans(doc.text)
    if not spans:
        return []
    sents = [doc.text[s:e] for s, e in spans]
    vecs = embedder.encode(sents)
    sims = np.array([float(vecs[i] @ vecs[i + 1]) for i in range(len(sents) - 1)]) if len(sents) > 1 else np.array([])
    thr = (sims.mean() - z * sims.std()) if len(sims) else -1.0

    groups: list[list[int]] = [[0]]
    for i in range(1, len(sents)):
        cur_len = spans[groups[-1][-1]][1] - spans[groups[-1][0]][0]
        brk = sims[i - 1] < thr and cur_len >= min_chars
        if brk or cur_len + (spans[i][1] - spans[i][0]) > max_chars:
            groups.append([i])
        else:
            groups[-1].append(i)

    out: list[Chunk] = []
    for g in groups:
        s, e = spans[g[0]][0], spans[g[-1]][1]
        body = doc.text[s:e].strip()
        if body:
            out.append(Chunk(_cid(doc, "semantic", len(out)), doc.doc_id, "text", body, body, "semantic", spans=[(s, e)]))
    return out


# -------------------------------------------------------------------------- layout
def _merge_spans(spans: list[Span]) -> list[Span]:
    """Join spans separated only by the block separator (<= 2 chars)."""
    out: list[Span] = []
    for s in spans:
        if out and s[0] - out[-1][1] <= 2:
            out[-1] = (out[-1][0], s[1])
        else:
            out.append(s)
    return out


def layout_chunks(doc: ParsedDoc, size: int = 800) -> list[Chunk]:
    out: list[Chunk] = []
    stack: list[Block] = []  # heading path
    buf: list[Block] = []
    buf_len = 0

    def section() -> str:
        return " > ".join(h.text for h in stack)

    def ctx_spans() -> list[Span]:
        return [(h.start, h.end) for h in stack]

    def emit(body: str, spans: list[Span], extra_ctx: list[Span] | None = None, page: int | None = None, prefix: str = "") -> None:
        body = body.strip()
        if not body:
            return
        sec = section()
        text = (sec + "\n" if sec else "") + (prefix + "\n" if prefix else "") + body
        out.append(
            Chunk(
                _cid(doc, "layout", len(out)), doc.doc_id, "text", text, body, "layout",
                page=page, section=sec, spans=_merge_spans(spans),
                context_spans=ctx_spans() + (extra_ctx or []),
            )
        )

    def flush() -> None:
        nonlocal buf, buf_len
        if buf:
            emit("\n\n".join(b.text for b in buf), [(b.start, b.end) for b in buf], page=buf[0].page)
        buf, buf_len = [], 0

    for b in doc.blocks:
        if b.type == "image":
            continue
        if b.type == "heading":
            flush()
            while stack and stack[-1].level >= b.level:
                stack.pop()
            stack.append(b)
            continue
        if b.type == "table":
            flush()
            lines = b.text.split("\n")
            header, rows = lines[0], lines[1:]
            # absolute offsets of each line within the doc text
            offs, pos = [], b.start
            for ln in lines:
                offs.append((pos, pos + len(ln)))
                pos += len(ln) + 1
            if len(b.text) <= size * 1.5 or len(rows) <= 1:
                emit(b.text, [(b.start, b.end)], page=b.page)
            else:
                group: list[int] = []
                glen = len(header)
                for ri in range(1, len(lines)):
                    if group and glen + len(lines[ri]) + 1 > size:
                        emit(header + "\n" + "\n".join(lines[g] for g in group), [offs[g] for g in group], [offs[0]], b.page)
                        group, glen = [], len(header)
                    group.append(ri)
                    glen += len(lines[ri]) + 1
                if group:
                    emit(header + "\n" + "\n".join(lines[g] for g in group), [offs[g] for g in group], [offs[0]], b.page)
            continue
        # paragraph / list / code
        if len(b.text) > size:
            flush()
            sp = sentence_spans(b.text, b.start)
            cur: list[Span] = []
            for s in sp:
                if cur and s[1] - cur[0][0] > size:
                    emit(doc.text[cur[0][0] : cur[-1][1]], [(cur[0][0], cur[-1][1])], page=b.page)
                    cur = []
                cur.append(s)
            if cur:
                emit(doc.text[cur[0][0] : cur[-1][1]], [(cur[0][0], cur[-1][1])], page=b.page)
            continue
        if buf and buf_len + len(b.text) > size:
            flush()
        buf.append(b)
        buf_len += len(b.text) + 2
    flush()
    return out


# --------------------------------------------------------------------------- images
def image_chunks(doc: ParsedDoc, vision: dict, strategy: str, with_section: bool = False, use_alt: bool = True) -> list[Chunk]:
    """One chunk per image. Text = alt/caption from the document + VLM caption + OCR text.

    ``vision`` maps image path -> VisionResult (see ingest.vision)."""
    out: list[Chunk] = []
    stack: list[Block] = []
    k = 0
    for b in doc.blocks:
        if b.type == "heading":
            while stack and stack[-1].level >= b.level:
                stack.pop()
            stack.append(b)
        elif b.type == "image" and b.image_path:
            v = vision.get(b.image_path)
            alt = b.meta.get("alt", "") if use_alt else ""  # use_alt=False: pixel-only retrieval mode
            cap = getattr(v, "caption", "") if v else ""
            ocr = getattr(v, "ocr_text", "") if v else ""
            # use_alt=False is *pixel-only* mode: no document-derived text (caption OR heading path) may
            # reach an image chunk, otherwise the text channels could find it without reading pixels.
            with_section = with_section and use_alt
            sec = " > ".join(h.text for h in stack) if with_section else ""
            body = "\n".join(x for x in (alt, cap, ocr) if x)
            text = (sec + "\n" if sec else "") + body
            out.append(
                Chunk(
                    f"{doc.doc_id}::img::{k}", doc.doc_id, "image", text or alt or "image", body, strategy,
                    page=b.page, section=sec, image_path=b.image_path,
                    context_spans=[(h.start, h.end) for h in stack] if with_section else [],
                    meta={"alt": alt, "caption": cap, "ocr": ocr},
                )
            )
            k += 1
    return out


def chunk_document(
    doc: ParsedDoc,
    strategy: str,
    vision: dict | None = None,
    embedder=None,
    size: int = 800,
    overlap: int = 120,
    use_alt: bool = True,
) -> list[Chunk]:
    if strategy == "fixed":
        text = fixed_chunks(doc, size, overlap)
    elif strategy == "semantic":
        if embedder is None:
            raise ValueError("semantic chunking needs a text embedder")
        text = semantic_chunks(doc, embedder, max_chars=int(size * 1.25))
    elif strategy == "layout":
        text = layout_chunks(doc, size)
    else:
        raise ValueError(f"unknown chunking strategy {strategy!r}; choose from {STRATEGIES}")
    return text + image_chunks(doc, vision or {}, strategy, with_section=(strategy == "layout"), use_alt=use_alt)
