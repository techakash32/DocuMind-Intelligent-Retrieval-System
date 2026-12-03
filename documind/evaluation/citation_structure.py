"""Structural validity of citation pointers: can the citation mechanism even be correct?

For each query, take the chunk the answerer would cite (the top-ranked chunk) and relate it to the gold evidence span, WITHOUT any LLM:

  covers                 the chunk fully contains the gold evidence (a correct citation is possible)
  partial_overlap        right document, overlaps the evidence but does not contain all of it (evidence fragmented by chunking)
  right_doc_wrong_offset right document, but the span/image is elsewhere
  wrong_document         a different document

`covers` at top-1 is a hard ceiling on citation correctness for a one-chunk citation; the answerer cannot beat the structure it is handed.
Runs on stand-ins when the retriever is BM25-only (real) because no embedding is involved.
"""
from __future__ import annotations

from collections import Counter

from documind.evaluation.benchmark import EvidenceResolver

ORDER = ["covers", "partial_overlap", "right_doc_wrong_offset", "wrong_document"]  # best -> worst


def _overlaps(chunk, spans) -> bool:
    return any(s < b and e > a for s, e in chunk.spans for a, b in spans)


def item_relation(chunk, item: dict, res: EvidenceResolver) -> str:
    if item["kind"] == "image":
        if chunk.modality == "image" and chunk.image_id == item["image"]:
            return "covers"
        return "right_doc_wrong_offset" if chunk.doc_id == item["doc"] else "wrong_document"
    if chunk.doc_id != item["doc"]:
        return "wrong_document"
    if chunk.modality == "image":
        return "right_doc_wrong_offset"
    if res.covers(chunk, item):
        return "covers"
    return "partial_overlap" if _overlaps(chunk, res.spans(item)) else "right_doc_wrong_offset"


def pointer_class(chunk, items: list[dict], res: EvidenceResolver) -> str:
    """Best relation over the gold items (a multi-evidence answer may legitimately cite any one of them)."""
    return min((item_relation(chunk, it, res) for it in items), key=ORDER.index)


def structural_ceiling(index, queries, retrieve_fn, k: int = 5) -> dict:
    """``retrieve_fn(question) -> ranked chunks``. Distribution of the top-1 pointer class, and top-k coverage."""
    res = EvidenceResolver(index.docs)
    per: dict[str, dict] = {}
    for q in queries:
        if not q.answerable:
            continue
        ranked = retrieve_fn(q.question)[:k]
        if not ranked:
            per[q.qid] = {"type": q.type, "top1": "wrong_document", "any_covers": False, "complete": False}
            continue
        per[q.qid] = {"type": q.type, "top1": pointer_class(ranked[0], q.evidence, res),
                      "any_covers": any(pointer_class(c, q.evidence, res) == "covers" for c in ranked),
                      "complete": len(res.covered_items(ranked, q.evidence)) == len(q.evidence)}
    n = len(per)
    dist = Counter(v["top1"] for v in per.values())
    by_type = {}
    for t in sorted({v["type"] for v in per.values()}):
        sub = [v for v in per.values() if v["type"] == t]
        by_type[t] = {"n": len(sub), "top1_covers": sum(v["top1"] == "covers" for v in sub) / len(sub)}
    return {"n": n, "top1": {c: dist.get(c, 0) / max(n, 1) for c in ORDER}, "top1_covers": dist.get("covers", 0) / max(n, 1),
            "topk_any_covers": sum(v["any_covers"] for v in per.values()) / max(n, 1), "topk_complete": sum(v["complete"] for v in per.values()) / max(n, 1),
            "by_type": by_type, "per_query": per}
