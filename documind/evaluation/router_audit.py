"""Router classifier audit and lexicon ablation. Needs no models (the audit); the simulated gain uses per-query
retrieval hits from a fusion-matrix run (stand-ins give plumbing only).

The router is a text classifier: "does this query need the visual channel?". Its ground truth is in the benchmark
(the gold evidence includes an image). End-to-end router gain cannot exceed what the classifier gets right, so auditing the classifier
bounds the gain WITHOUT retrieval, and perturbing the lexicon measures how much of the result depends on the author's word choices.
"""
from __future__ import annotations

import json
import random
import re

import numpy as np

from documind.evaluation.stats import paired_bootstrap
from documind.retrieval.retriever import is_visual_query
from documind.text import tokenize


def needs_pixels(q) -> bool:
    """Ground truth: the gold evidence includes an image."""
    return any(it["kind"] == "image" for it in q.evidence)


RECALL_FLOOR = 0.5   # pre-registered: the router must route >= half of the image-evidence queries of the group H2b is evaluated on
FLOOR_MIN_N = 5      # groups with fewer image-evidence queries are reported but cannot decide the floor


def classifier_audit(queries, lexicon) -> dict:
    tp = fp = fn = tn = 0
    by: dict[str, dict] = {}
    by_group: dict[str, dict] = {}
    for q in queries:
        t, p = needs_pixels(q), is_visual_query(q.question, lexicon)
        tp, fp, fn, tn = tp + (t and p), fp + (p and not t), fn + (t and not p), tn + (not t and not p)
        key = "tp" if t and p else "fp" if p else "fn" if t else "tn"
        by.setdefault(q.type, {"tp": 0, "fp": 0, "fn": 0, "tn": 0})[key] += 1
        by_group.setdefault(q.group, {"tp": 0, "fp": 0, "fn": 0, "tn": 0})[key] += 1
    f = lambda tp, fp, fn: (tp / (tp + fp) if tp + fp else 0.0, tp / (tp + fn) if tp + fn else 0.0)
    P, R = f(tp, fp, fn)
    summ = lambda d: {t: {**c, "recall": (c["tp"] / (c["tp"] + c["fn"]) if c["tp"] + c["fn"] else None), "image_queries": c["tp"] + c["fn"]} for t, c in sorted(d.items())}
    return {"n": len(queries), "precision": P, "recall": R, "f1": 2 * P * R / (P + R) if P + R else 0.0, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "by_type": summ(by), "by_group": summ(by_group)}


def router_floor(audit: dict, group: str = "visual_only", floor: float = RECALL_FLOOR) -> dict:
    """The pre-registered recall floor on the group H2b is evaluated on. If it fails, H2b is UNTESTABLE and the router is not adopted."""
    g = audit["by_group"].get(group)
    if not g or g["image_queries"] < FLOOR_MIN_N:
        return {"group": group, "ok": False, "recall": None, "n": (g or {}).get("image_queries", 0), "reason": f"fewer than {FLOOR_MIN_N} image-evidence queries in '{group}'"}
    return {"group": group, "ok": g["recall"] >= floor, "recall": g["recall"], "n": g["image_queries"], "floor": floor,
            "reason": "" if g["recall"] >= floor else f"router recall {g['recall']:.2f} < floor {floor:.2f} on '{group}'"}


def router_scope(audit: dict, floor: float = RECALL_FLOOR) -> dict:
    """Which image-evidence groups the router can claim anything about: those where it actually fires. Elsewhere the router is the identity."""
    return {g: {"recall": c["recall"], "n": c["image_queries"], "in_scope": (c["recall"] or 0) >= floor} for g, c in audit["by_group"].items() if c["image_queries"] >= FLOOR_MIN_N}


def keyword_confusion(queries, lexicon) -> dict:
    """Which lexicon words fire on which query types, and which never fire. The classifier is a pure ANY-MATCH over the lexicon, so a type with
    recall 0 means NO lexicon word occurs in any of its queries (diagnosis (a)); it cannot be 'ranked below text' or 'overridden' (there is no scoring)."""
    words = {}
    for w in lexicon:
        by_type: dict[str, int] = {}
        img = non = 0
        for q in queries:
            if w in set(re.findall(r"[a-z]+", q.question.lower())):
                by_type[q.type] = by_type.get(q.type, 0) + 1
                img += needs_pixels(q)
                non += not needs_pixels(q)
        words[w] = {"by_type": by_type, "fires_on_image_queries": img, "fires_on_text_queries": non}
    types = sorted({q.type for q in queries if needs_pixels(q)})
    diag = {}
    for t in types:
        qs = [q for q in queries if q.type == t]
        routed = sum(is_visual_query(q.question, lexicon) for q in qs)
        diag[t] = {"n": len(qs), "routed": routed, "recall": routed / len(qs),
                   "diagnosis": ("no lexicon word occurs in any of these queries (any-match classifier: cannot rank or override); wording never names a visual"
                                 if routed == 0 else "fires on all of them" if routed == len(qs) else "fires on some")}
    return {"words": words, "never_fire": sorted(w for w, c in words.items() if not c["by_type"]), "false_positive_words": sorted(w for w, c in words.items() if c["fires_on_text_queries"]),
            "image_types": diag}


def compare_lexicons(queries, candidates: dict[str, list[str]]) -> dict:
    out = {}
    for name, lex in candidates.items():
        a = classifier_audit(queries, lex)
        out[name] = {"size": len(lex), "precision": a["precision"], "recall": a["recall"], "f1": a["f1"],
                     "recall_by_type": {t: c["recall"] for t, c in a["by_type"].items() if c["image_queries"]}, "false_positives": a["fp"]}
    return out


PLAN_AUGMENTATION = ["axis", "plot", "spine", "legend", "series", "scale"]


def caption_lexicon(docs, min_alt_docs: int = 2) -> list[str]:
    """Data-derived keywords: tokens in >= 2 image alt texts that occur in NO text block. Derived from the same corpus the benchmark was written on,
    so it is still author-dependent (alt texts and queries share a template vocabulary); it is a diagnostic, not independent evidence."""
    from collections import defaultdict

    alt, txt = defaultdict(int), defaultdict(int)
    for d in docs:
        for b in d.blocks:
            if b.type == "image":
                for t in set(tokenize(b.meta.get("alt", ""))):
                    alt[t] += 1
            elif b.type != "heading":
                for t in set(tokenize(b.text)):
                    txt[t] += 1
    return sorted(t for t in alt if alt[t] >= min_alt_docs and txt[t] == 0 and t.isalpha())


def simulated_gain(queries, per_query: dict, lexicon) -> dict | None:
    """Pure-CLIP-on-routed-queries vs plain RRF, per query, paired. An optimistic upper-ish proxy for the router (the real router blends
    weights). Needs per_query['clip'] and per_query['fused'] (from `eval fusion-matrix`)."""
    if "clip" not in per_query or "fused" not in per_query:
        return None
    qm = {q.qid: q for q in queries}
    ids = sorted(i for i in per_query["fused"] if i in qm)
    fused = [per_query["fused"][i]["hit"] for i in ids]
    routed = [per_query["clip"][i]["hit"] if is_visual_query(qm[i].question, lexicon) else per_query["fused"][i]["hit"] for i in ids]
    r = paired_bootstrap(routed, fused)
    return {"n": len(ids), "gain_pts": 100 * r["mean_diff"], "lo": 100 * r["lo"], "hi": 100 * r["hi"], "n_routed": sum(is_visual_query(qm[i].question, lexicon) for i in ids)}


def _eval(queries, per_query, lexicon) -> dict:
    a = classifier_audit(queries, lexicon)
    g = simulated_gain(queries, per_query, lexicon) if per_query else None
    return {"f1": a["f1"], "precision": a["precision"], "recall": a["recall"], "gain_pts": g["gain_pts"] if g else None}


def corpus_vocab(doc_texts: list[str], exclude: set[str]) -> list[str]:
    seen = {t for text in doc_texts for t in tokenize(text) if t.isalpha() and len(t) > 2}
    return sorted(seen - exclude)


def expand_lexicon(client, model: str, seed_words: list[str], n: int = 30) -> list[str]:
    """Ask a (different) local model for related words. It sees ONLY the seed keywords, never queries or labels."""
    raw = client.chat(model, [{"role": "user", "content": "These words signal that a question is about a picture, chart or screen rather than text: "
                               + ", ".join(seed_words) + f". List {n} other single English words or short noun forms people use for the same idea. "
                               "Reply with a JSON array of lowercase strings only."}], temperature=0.0, json_mode=False, think=False, num_ctx=4096)  # qwen3.x would otherwise think for minutes
    m = re.search(r"\[.*\]", raw, re.S)
    try:
        words = json.loads(m.group(0)) if m else []
    except json.JSONDecodeError:
        words = []
    return sorted({w.strip().lower() for w in words if isinstance(w, str) and re.fullmatch(r"[a-z]{3,20}", w.strip().lower())} - set(seed_words))


def lexicon_ablation(queries, lexicon: list[str], vocab: list[str], per_query: dict | None = None, n_random: int = 300, seed: int = 0, expansion: list[str] | None = None) -> dict:
    base = _eval(queries, per_query, lexicon)
    out = {"baseline": base, "lexicon_size": len(lexicon)}
    loo = {w: _eval(queries, per_query, [x for x in lexicon if x != w]) for w in lexicon}
    out["A_leave_one_out"] = {"per_word": loo, **_range(loo.values())}
    rng = random.Random(seed)
    draws = [_eval(queries, per_query, rng.sample(vocab, len(lexicon))) for _ in range(n_random)]
    out["B_random_replacement"] = {"n_draws": n_random, **_dist(draws)}
    if expansion is not None:
        out["C_expansion"] = {"added": expansion, **_eval(queries, per_query, sorted(set(lexicon) | set(expansion)))}
    # the portfolio range: spread of F1 (and gain, when available) across the author-controlled perturbations A (+ C)
    pert = list(loo.values()) + ([out["C_expansion"]] if expansion is not None else [])
    out["range"] = _range(pert)
    return out


def _range(evals) -> dict:
    ev = list(evals)
    r = {"f1_min": min(e["f1"] for e in ev), "f1_max": max(e["f1"] for e in ev)}
    g = [e["gain_pts"] for e in ev if e["gain_pts"] is not None]
    if g:
        r.update(gain_min=min(g), gain_max=max(g))
    return r


def _dist(draws) -> dict:
    f1 = np.array([d["f1"] for d in draws])
    r = {"f1_mean": float(f1.mean()), "f1_p05": float(np.quantile(f1, 0.05)), "f1_p95": float(np.quantile(f1, 0.95))}
    g = np.array([d["gain_pts"] for d in draws if d["gain_pts"] is not None])
    if len(g):
        r.update(gain_mean=float(g.mean()), gain_p05=float(np.quantile(g, 0.05)), gain_p95=float(np.quantile(g, 0.95)))
    return r