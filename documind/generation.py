"""Prompting, context formatting and citation resolution."""
from __future__ import annotations

from documind.facts import pairs_for_prompt
from documind.guardrail import parse_citations
from documind.schema import Chunk

ABSTAIN_TOKEN = "INSUFFICIENT_EVIDENCE"

SYSTEM_PROMPT = f"""You are DocuMind, a careful knowledge assistant. Answer using ONLY the numbered context items below. Some items are text passages; items marked IMAGE describe a picture (caption plus text read from it).

Rules:
1. Cite every claim with the number of the context item that supports it, like [1] or [2][3]. Never cite a number that is not in the context.
2. If the context does not contain the answer, reply with exactly {ABSTAIN_TOKEN} and nothing else. Do not guess and do not use outside knowledge.
3. If the question could refer to several different things in the context (for example two products sharing a model code), give the answer for each one, or ask which one is meant.
4. If documents conflict, prefer the one that states it is the latest version or supersedes the other.
5. Be concise, but always answer in a full sentence, never with only a citation.
6. For charts, tables and comparisons (highest, lowest, largest, smallest, share, trend, drop, growth): first copy every relevant label with its value exactly as written in the context, then compare the numbers one by one, and only then state the answer. "Highest" means the largest number, "lowest" the smallest. Never pair a value with a label unless they appear together in the context.

Context:
{{context}}
"""


def format_context(chunks: list[Chunk]) -> str:
    blocks = []
    for i, c in enumerate(chunks, 1):
        if c.modality == "image":
            body = c.body or c.text
            facts = pairs_for_prompt(body)
            extra = f"\nExtracted values (label = value): {facts}" if facts else ""
            blocks.append(f"[{i}] IMAGE ({c.image_id})\n{body}{extra}")
        else:
            where = c.doc_id + (f", page {c.page}" if c.page else "") + (f", section: {c.section}" if c.section else "")
            blocks.append(f"[{i}] ({where})\n{c.body}")
    return "\n\n".join(blocks)


def build_messages(question: str, chunks: list[Chunk]) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT.format(context=format_context(chunks))},
        {"role": "user", "content": question},
    ]


def resolve_citations(answer: str, chunks: list[Chunk]) -> list[dict]:
    """Map [n] markers back to chunks. Out-of-range numbers are dropped here and reported
    separately by guardrail.post_check as dangling citations."""
    seen, out = set(), []
    for n in parse_citations(answer):
        if 1 <= n <= len(chunks) and n not in seen:
            seen.add(n)
            c = chunks[n - 1]
            out.append({"n": n, "chunk_id": c.chunk_id, "doc": c.doc_id, "page": c.page, "image": c.image_id, "label": c.citation_label()})
    return out
