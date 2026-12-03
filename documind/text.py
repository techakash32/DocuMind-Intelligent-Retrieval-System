"""Shared text utilities: tokenizer, sentence splitter, normalisation."""
from __future__ import annotations

import re

STOPWORDS = frozenset(
    "a an the and or of to in on for with is are was were be been by at as it its this that "
    "these those from into than then do does did how what which who whom when where why can "
    "could should would may might must will shall about under over per via not no me my our "
    "your their there here has have had".split()
)

_TOKEN = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*")
_SPLIT = re.compile(r"[-_.]")


def _stem(tok: str) -> str:
    """Tiny plural stemmer; enough to match 'hours'/'hour' without a dependency."""
    if len(tok) > 4 and tok.endswith("ies"):
        return tok[:-3] + "y"
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
        return tok[:-1]
    return tok


def tokenize(text: str, keep_stopwords: bool = False) -> list[str]:
    """Lowercase word tokens. Compounds like ``err-4471`` or ``12.4`` are emitted
    both whole and split, so exact-ID queries and partial queries both match."""
    out: list[str] = []
    for m in _TOKEN.finditer(text.lower()):
        tok = m.group(0)
        parts = [p for p in _SPLIT.split(tok) if p]
        if len(parts) > 1:
            out.append(tok)
            out.extend(parts)
        else:
            out.append(tok)
    if not keep_stopwords:
        out = [t for t in out if t not in STOPWORDS]
    return [_stem(t) for t in out]


_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


def sentence_spans(text: str, offset: int = 0) -> list[tuple[int, int]]:
    """Return (start, end) character spans of sentences / lines within ``text``."""
    spans: list[tuple[int, int]] = []
    pos = 0
    for m in _SENT_SPLIT.finditer(text):
        if m.start() > pos:
            spans.append((pos, m.start()))
        pos = m.end()
    if pos < len(text):
        spans.append((pos, len(text)))
    return [(s + offset, e + offset) for s, e in spans if text[s:e].strip()]


def norm_text(s: str) -> str:
    """Normalise for containment checks: case, thousands separators, currency, spaces."""
    s = s.lower()
    s = re.sub(r"(?<=\d),(?=\d)", "", s)
    s = s.replace("$", "")
    return re.sub(r"\s+", " ", s).strip()
