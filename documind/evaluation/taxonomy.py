"""Failure taxonomy.

Every query ends in exactly one label. Precedence follows the pipeline, so the label is
the *earliest* stage whose failure explains the outcome:

  index/retrieval  R4 chunk_fragmented   evidence not intact in any chunk (cut by chunk boundaries / image not indexed)
                   R5 ranked_below_cutoff evidence retrieved but below the context cutoff k
                   R2 wrong_modality      pool/context had the wrong modality (text where an image was needed, or vice versa)
                   R1 missed_evidence     evidence never surfaced by any channel
                   R3 partial_retrieval   multi-evidence query: some, not all, evidence retrieved
  vision           V1 vision_extraction_miss  right image retrieved but its extracted text lacks what is needed
  generation       G1 hallucination       wrong answer containing values absent from the context
                   G2 wrong_answer        evidence complete, answer wrong (misread / reasoning error)
                   G3 incomplete_answer   some but not all required facts given
                   G4 wrong_citation      answer right, citations do not support it
                   G5 missing_citation    answer right, no citations
  guardrail        A1 unsupported_answer  unanswerable query that was answered anyway
                   A2 over_abstention     abstained although complete evidence was in context
  ok               ok / correct_abstention
"""
from __future__ import annotations

from documind.evaluation.benchmark import EvidenceResolver, Query
from documind.evaluation.metrics import citation_metrics, needs_satisfied, score_answer
from documind.guardrail import unsupported_tokens

STAGE = {
    "ok": "ok",
    "correct_abstention": "ok",
    "R1_missed_evidence": "retrieval",
    "R2_wrong_modality": "retrieval",
    "R3_partial_retrieval": "retrieval",
    "R4_chunk_fragmented": "retrieval",
    "R5_ranked_below_cutoff": "retrieval",
    "V1_vision_extraction_miss": "vision",
    "G1_hallucination": "generation",
    "G2_wrong_answer": "generation",
    "G3_incomplete_answer": "generation",
    "G4_wrong_citation": "generation",
    "G5_missing_citation": "generation",
    "A1_unsupported_answer": "guardrail",
    "A2_over_abstention": "guardrail",
}
LABELS = list(STAGE)


def _item_cause(item: dict, ctx: list, cands: list, all_chunks: list, res: EvidenceResolver) -> str:
    if not res.item_exists_in_index(all_chunks, item):
        return "R4_chunk_fragmented"
    if res.item_exists_in_index(cands, item):
        return "R5_ranked_below_cutoff"
    want_image = item["kind"] == "image"
    has_image = any(c.modality == "image" for c in ctx)
    has_text = any(c.modality == "text" for c in ctx)
    if (want_image and not has_image) or (not want_image and not has_text):
        return "R2_wrong_modality"
    return "R1_missed_evidence"


def diagnose_retrieval(q: Query, ctx: list, cands: list, all_chunks: list, res: EvidenceResolver) -> tuple[str | None, str]:
    """Return (label, detail) if retrieval/vision failed, else (None, '')."""
    items = q.evidence
    covered = res.covered_items(ctx, items)
    if len(covered) < len(items):
        causes = [_item_cause(it, ctx, cands, all_chunks, res) for i, it in enumerate(items) if i not in covered]
        if covered:
            return "R3_partial_retrieval", "missing-item causes: " + ",".join(causes)
        return causes[0], ""
    # all evidence retrieved: can a text pipeline read what it needs from the image chunks?
    for i, it in enumerate(items):
        if it["kind"] == "image" and it.get("needs"):
            chunk = next(c for c in ctx if res.covers(c, it))
            if not needs_satisfied(chunk.text, it["needs"], strict=True):
                return "V1_vision_extraction_miss", f"image {it['image']}: extracted text lacks {it['needs']}"
    return None, ""


def classify(rec: dict, q: Query, by_id: dict, all_chunks: list, res: EvidenceResolver) -> dict:
    """``rec`` is one trace record (see runner). Returns {label, stage, detail, safe, unguarded}."""
    ctx = [by_id[i] for i in rec["context_ids"]]
    cands = [by_id[i] for i in rec["candidate_ids"]]
    full = rec["stage"] == "full"
    abstained = rec["abstained"]

    def out(label, detail="", safe=False, unguarded=False):
        return {"label": label, "stage": STAGE[label], "detail": detail, "safe": safe, "unguarded": unguarded}

    if not q.answerable:
        return out("correct_abstention") if abstained else out("A1_unsupported_answer", "answered an unanswerable query" if full else "gate let an unanswerable query through")

    fail, detail = diagnose_retrieval(q, ctx, cands, all_chunks, res)

    if abstained:
        if fail is None:
            return out("A2_over_abstention", rec.get("abstain_reason", ""))
        return out(fail, detail + " (abstained)", safe=True)

    if not full:  # retrieval-only run
        return out(fail, detail) if fail else out("ok")

    sc = score_answer(rec["answer"], q.answer)
    cited = [by_id[i] for i in rec["citations"] if i in by_id]
    if sc["correct"]:
        if not rec["citations"]:
            return out("G5_missing_citation")
        if not citation_metrics(cited, q.evidence, res)["correct"]:
            return out("G4_wrong_citation", "cited chunks do not cover the gold evidence")
        return out("ok")

    if fail is not None:
        return out(fail, detail, unguarded=True)  # answered wrongly without the evidence: the gate should have stopped it
    computed = bool(q.answer and q.answer.get("computed"))
    ctx_text = " ".join(c.text for c in ctx)
    allow = [a for g in (q.answer or {}).get("groups", []) for a in g] if computed else []
    bad = unsupported_tokens(rec["answer"], ctx_text, q.question, allow)
    if bad and not computed:
        return out("G1_hallucination", f"values not in context: {bad}")
    if 0 < sc["matched"] < sc["total"]:
        return out("G3_incomplete_answer", f"{sc['matched']}/{sc['total']} required facts")
    return out("G2_wrong_answer")
