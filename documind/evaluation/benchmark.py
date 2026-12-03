"""Benchmark schema, loading, validation, and evidence resolution.

A query's gold evidence is a list of *items*; every item must be covered for the query
to be fully supported:

  {"doc": "policies/x_v2.md", "kind": "text",  "quotes": ["exact span A", "exact span B"]}
  {"doc": "reports/q3.md",    "kind": "image", "image": "revenue_q3.png", "needs": ["12.4", ...]}

Text items are located by *quotes* in the document's canonical parsed text. A chunk
"covers" a text item iff it contains (content or injected context) every quote span, so
the same labels are valid for any chunking strategy. ``needs`` lists strings that must
appear in an image chunk's extracted text for a text-only pipeline to be able to answer
(used to detect vision-extraction failures separately from retrieval failures).
"""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

from documind.schema import Chunk, Span

QUERY_TYPES = [
    "factoid_text",
    "exact_id",
    "table_lookup",
    "multi_doc",
    "visual_chart",
    "visual_screenshot",
    "adversarial_version",
    "ambiguous",
    "unanswerable",
    # paraphrase-hard split (see synth_hard.py)
    "ph_text",
    "ph_visual",
    "ph_conflict",
]


@dataclass
class Query:
    qid: str
    type: str
    question: str
    answerable: bool
    evidence: list[dict] = field(default_factory=list)
    answer: dict | None = None
    split: str = "test"
    group: str = "lexical"  # lexical | paraphrase_hard | visual_only | conflict
    meta: dict = field(default_factory=dict)


def save_benchmark(queries: list[Query], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for q in queries:
            f.write(json.dumps(asdict(q), ensure_ascii=False) + "\n")


def load_benchmark(path: Path) -> list[Query]:
    return [Query(**json.loads(ln)) for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()]


class EvidenceResolver:
    """Resolves gold evidence against canonical document text (``doc_id -> text``)."""

    def __init__(self, docs: dict[str, str]):
        self.docs = docs
        self._cache: dict[tuple, list[Span]] = {}

    def spans(self, item: dict) -> list[Span]:
        key = (item["doc"], tuple(item["quotes"]))
        if key not in self._cache:
            text = self.docs[item["doc"]]
            out = []
            for q in item["quotes"]:
                s = text.find(q)
                if s < 0:
                    raise KeyError(f"evidence quote not found in {item['doc']}: {q[:60]!r}")
                out.append((s, s + len(q)))
            self._cache[key] = out
        return self._cache[key]

    def covers(self, chunk: Chunk, item: dict) -> bool:
        if item["kind"] == "image":
            return chunk.modality == "image" and chunk.image_id == item["image"]
        if chunk.modality != "text" or chunk.doc_id != item["doc"]:
            return False
        return all(chunk.covers(sp) for sp in self.spans(item))

    def covered_items(self, chunks: list[Chunk], items: list[dict]) -> set[int]:
        return {i for i, it in enumerate(items) if any(self.covers(c, it) for c in chunks)}

    def relevant_chunk(self, chunk: Chunk, items: list[dict]) -> bool:
        return any(self.covers(chunk, it) for it in items)

    def item_exists_in_index(self, chunks: list[Chunk], item: dict) -> bool:
        return any(self.covers(c, item) for c in chunks)

    def doc_hit(self, chunks: list[Chunk], items: list[dict]) -> bool:
        """Coarse doc-level relevance (what the old Recall@k in EVAL.md measured)."""
        gold = {it["doc"] for it in items}
        return any(c.doc_id in gold for c in chunks)


def validate_benchmark(queries: list[Query], docs: dict[str, str], image_ids: set[str]) -> list[str]:
    """Return a list of problems (empty = the benchmark is internally consistent)."""
    problems: list[str] = []
    seen = set()
    res = EvidenceResolver(docs)
    for q in queries:
        if q.qid in seen:
            problems.append(f"{q.qid}: duplicate qid")
        seen.add(q.qid)
        if q.type not in QUERY_TYPES:
            problems.append(f"{q.qid}: unknown type {q.type}")
        if q.answerable != bool(q.evidence):
            problems.append(f"{q.qid}: answerable flag inconsistent with evidence")
        for it in q.evidence:
            if it["kind"] == "image":
                if it["image"] not in image_ids:
                    problems.append(f"{q.qid}: image {it['image']} not in corpus")
                continue
            if it["doc"] not in docs:
                problems.append(f"{q.qid}: doc {it['doc']} missing")
                continue
            for quote in it["quotes"]:
                n = docs[it["doc"]].count(quote)
                if n != 1:
                    problems.append(f"{q.qid}: quote occurs {n}x in {it['doc']}: {quote[:50]!r}")
        if q.answerable and not q.answer:
            problems.append(f"{q.qid}: answerable query has no answer spec")
    return problems


def summarize(queries: list[Query]) -> dict:
    return {
        "n": len(queries),
        "by_type": dict(Counter(q.type for q in queries)),
        "by_split": dict(Counter(q.split for q in queries)),
        "answerable": sum(q.answerable for q in queries),
    }
