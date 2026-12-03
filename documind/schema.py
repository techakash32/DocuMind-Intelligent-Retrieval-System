"""Core data model.

Design note: every chunk records which character spans of the document's
*canonical text* it covers (``spans``) plus spans that were injected as context
(``context_spans``, e.g. the heading path or a repeated table header). Evaluation
labels are expressed as spans of the canonical text, so relevance is defined
independently of how any chunker happens to cut the document. That is what makes
the chunking ablation fair.
"""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field

Span = tuple[int, int]


@dataclass
class Block:
    """One structural element of a parsed document."""

    type: str  # heading | paragraph | list | table | code | image
    text: str
    start: int = 0
    end: int = 0
    page: int | None = None
    level: int = 0  # heading level
    image_path: str | None = None
    meta: dict = field(default_factory=dict)


@dataclass
class ParsedDoc:
    doc_id: str
    path: str
    blocks: list[Block]
    text: str = ""

    def finalize(self) -> "ParsedDoc":
        """Compute the canonical text (blocks joined by a blank line) and block offsets."""
        pos = 0
        parts: list[str] = []
        for i, b in enumerate(self.blocks):
            if i:
                pos += 2  # the "\n\n" separator
            b.start, b.end = pos, pos + len(b.text)
            pos = b.end
            parts.append(b.text)
        self.text = "\n\n".join(parts)
        return self


def _inside(inner: Span, outer: Span) -> bool:
    return outer[0] <= inner[0] and inner[1] <= outer[1]


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    modality: str  # "text" | "image"
    text: str  # what gets indexed / embedded / shown to the LLM
    body: str  # text without injected section prefix
    strategy: str
    page: int | None = None
    section: str = ""
    spans: list[Span] = field(default_factory=list)
    context_spans: list[Span] = field(default_factory=list)
    image_path: str | None = None
    meta: dict = field(default_factory=dict)

    @property
    def image_id(self) -> str | None:
        return os.path.basename(self.image_path) if self.image_path else None

    def covers(self, span: Span) -> bool:
        """True if ``span`` lies entirely inside the content (or injected context) of this chunk."""
        return any(_inside(span, s) for s in self.spans) or any(
            _inside(span, s) for s in self.context_spans
        )

    def to_json(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, d: dict) -> "Chunk":
        d = dict(d)
        d["spans"] = [tuple(s) for s in d.get("spans", [])]
        d["context_spans"] = [tuple(s) for s in d.get("context_spans", [])]
        return cls(**d)

    def citation_label(self) -> str:
        if self.modality == "image":
            return f"{self.image_id} (image)"
        page = f", p.{self.page}" if self.page else ""
        return f"{self.doc_id}{page}"
