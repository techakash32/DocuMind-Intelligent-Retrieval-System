"""Deterministic answers for chart / table questions.

Small local models often pair a number with the wrong label ("Q4 had 190" when Q3 did). When an image chunk's text contains a clean
series of ``label value`` pairs (``Q1 150, Q2 135, Q3 190, Q4 175``), questions like "which quarter had the highest revenue?" or
"what share is Support?" are answered by code from those pairs, with a citation. Anything not clearly matching falls back to the LLM, which
is also shown the extracted pairs as a clean list. Extraction is conservative: only an unbroken run of >= 3 simple pairs counts."""
from __future__ import annotations

import re
from dataclasses import dataclass
from statistics import median

from documind.text import tokenize

_SPLIT = re.compile(r"[;\n|]+|,\s+|\s{2,}|\s+and\s+")
_PAIR = re.compile(r"^(?P<label>[A-Za-z][A-Za-z0-9 &/.:'\-]{0,70}?)\s*[:=\-\u2013]?\s*[$\u20b9\u20ac\u00a3]?(?P<val>\d[\d,]*(?:\.\d+)?)\s*(?P<unit>%|ms|s|k|m|b|x)?\.?$", re.I)
_MAX = {"highest", "largest", "biggest", "greatest", "maximum", "max", "most", "peak", "top"}
_MIN = {"lowest", "smallest", "least", "minimum", "min", "fewest", "bottom"}
_STOP = {"which", "what", "who", "is", "are", "was", "were", "the", "a", "an", "of", "in", "on", "for", "had", "has", "have", "does", "do", "did",
         "share", "value", "number", "how", "much", "many", "show", "tell", "me", "chart", "graph", "table", "image", "picture", "figure", "by", "at", "to", "and"}


@dataclass
class Pair:
    label: str
    value: float
    shown: str  # value as written, with its unit


def extract_pairs(text: str) -> list[Pair]:
    """Longest unbroken run (>= 3) of simple ``label value`` segments, or []. Returns [] when a number
    right before the run could not be parsed, so a silently dropped first value can never skew "highest"/"lowest"."""
    segs = [s.strip() for s in _SPLIT.split(text or "")]
    raw: list = []
    for seg in segs:
        m = _PAIR.match(seg)
        if not m:
            raw.append(None)
            continue
        label = re.sub(r"\s+", " ", m["label"]).strip(" .:-")
        try:
            val = float(m["val"].replace(",", ""))
        except ValueError:
            raw.append(None)
            continue
        raw.append([label, val, m["val"] + (m["unit"] or "")] if label else None)
    best, best_start, cur, cur_start = [], 0, [], 0
    for i, r in enumerate(raw + [None]):
        if r is None:
            if len(cur) > len(best):
                best, best_start = cur, cur_start
            cur = []
        else:
            if not cur:
                cur_start = i
            cur.append(r)
    if len(best) < 3:
        return []
    # "Chart: Acme Corp revenue Q1 150" -> keep only as many trailing words as the other labels have
    k = max(1, int(round(median(len(r[0].split()) for r in best[1:]))))
    words = best[0][0].split()
    if len(words) > k:
        best[0][0] = " ".join(words[-k:])
    if any(len(r[0].split()) > 4 or ":" in r[0] for r in best):
        return []
    if best_start > 0 and re.search(r"\d\s*(%|ms|s|k|m|b|x)?\.?$", segs[best_start - 1], re.I):
        return []
    labels = [r[0].lower() for r in best]
    if len(set(labels)) < len(labels):
        return []
    return [Pair(r[0], r[1], r[2]) for r in best]


def pairs_for_prompt(text: str) -> str:
    p = extract_pairs(text)
    return "; ".join(f"{x.label} = {x.shown}" for x in p) if p else ""


def _content_terms(question: str) -> set[str]:
    return {t for t in tokenize(question) if t not in _STOP and t not in _MAX and t not in _MIN}


def answer(question: str, chunks) -> tuple[str, int] | None:
    """Return (answer text with [n] citation, n) or None to let the LLM answer."""
    q = question.lower()
    qwords = set(re.findall(r"[a-z]+", q))
    want_max, want_min = bool(qwords & _MAX), bool(qwords & _MIN)
    if want_max == want_min:
        want_max = want_min = False
    terms = _content_terms(question)
    if not terms:
        return None
    for n, c in enumerate(chunks[:2], 1):
        if c.modality != "image":
            continue
        text = c.body or c.text
        pairs = extract_pairs(text)
        if not pairs:
            continue
        chunk_terms = set(tokenize(text))
        if terms and not (terms & chunk_terms):
            continue
        if want_max or want_min:
            target = max(p.value for p in pairs) if want_max else min(p.value for p in pairs)
            hit = [p for p in pairs if p.value == target]
            word = "highest" if want_max else "lowest"
            if len(hit) == 1:
                return f"{hit[0].label} has the {word} value: {hit[0].shown} [{n}].", n
            return f"{' and '.join(p.label for p in hit)} are tied for the {word} value: {hit[0].shown} [{n}].", n
        named = [p for p in pairs if re.search(rf"(?<![a-z0-9]){re.escape(p.label.lower())}(?![a-z0-9])", q)]
        if len(named) == 1 and re.match(r"\s*(what|how much|how many|which value|tell me)", q):
            return f"{named[0].label}: {named[0].shown} [{n}].", n
    return None
