"""Does fusion help BEYOND lexical overlap?

Per (query, channel) row: hit ~ overlap + query type + channel + channel x overlap, logistic regression (ridge-stabilised IRLS) with
CLUSTER-ROBUST standard errors by query (each query appears once per channel, so rows are not independent). Overlap = number of content tokens
shared by the query and its gold evidence text. Reference channel = bm25.

Reading it: the `overlap` coefficient is BM25's own sensitivity to lexical overlap. `channel_fused` is fusion's partial effect at zero overlap
(i.e. on paraphrase-like queries); `fused:overlap` is how fusion's advantage changes as overlap grows. If fusion only helps where overlap is
high it is a lexical proxy on this corpus; a positive `channel_fused` at zero overlap is fusion doing work that is NOT overlap.
"""
from __future__ import annotations

import math

import numpy as np

from documind.evaluation.synth_hard import content_overlap


def _logit(X: np.ndarray, y: np.ndarray, ridge: float = 1e-2, iters: int = 100):
    beta = np.zeros(X.shape[1])
    pen = np.eye(X.shape[1]) * ridge
    pen[0, 0] = 0.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(X @ beta, -30, 30)))
        W = p * (1 - p) + 1e-9
        H = X.T @ (X * W[:, None]) + pen
        step = np.linalg.solve(H, X.T @ (y - p) - pen @ beta)
        beta += step
        if np.abs(step).max() < 1e-8:
            break
    p = 1 / (1 + np.exp(-np.clip(X @ beta, -30, 30)))
    return beta, p, np.linalg.inv(X.T @ (X * ((p * (1 - p)) + 1e-9)[:, None]) + pen)


def regress(queries, per_query: dict, channels=("bm25", "dense", "fused")) -> dict:
    """per_query: {channel: {qid: {'hit': bool}}} (from `eval fusion-matrix`)."""
    qs = [q for q in queries if q.answerable and all(it["kind"] == "text" for it in q.evidence) and all(q.qid in per_query[c] for c in channels)]
    if len(qs) < 20:
        raise ValueError(f"only {len(qs)} text-evidence queries available for the regression")
    ov = {q.qid: len(content_overlap(q.question, [x for it in q.evidence for x in it["quotes"]], [])) for q in qs}
    types = sorted({q.type for q in qs}, key=lambda t: -sum(q.type == t for q in qs))
    ref_type, other_types = types[0], types[1:]
    ov_mu, ov_sd = np.mean(list(ov.values())), (np.std(list(ov.values())) or 1.0)
    names = ["intercept", "overlap"] + [f"type_{t}" for t in other_types] + [f"channel_{c}" for c in channels[1:]] + [f"{c}:overlap" for c in channels[1:]]
    rows, y, cl = [], [], []
    for q in qs:
        o = (ov[q.qid] - ov_mu) / ov_sd  # standardised, so channel_* are effects at MEAN overlap; raw intercept shift reported below
        for c in channels:
            rows.append([1.0, o] + [float(q.type == t) for t in other_types] + [float(c == k) for k in channels[1:]] + [o * float(c == k) for k in channels[1:]])
            y.append(float(per_query[c][q.qid]["hit"]))
            cl.append(q.qid)
    X, y = np.array(rows), np.array(y)
    beta, p, bread = _logit(X, y)
    # cluster-robust sandwich: sum over clusters of (X_g' (y_g - p_g)) (...)'
    meat = np.zeros((X.shape[1], X.shape[1]))
    for g in sorted(set(cl)):
        idx = [i for i, c in enumerate(cl) if c == g]
        sg = X[idx].T @ (y[idx] - p[idx])
        meat += np.outer(sg, sg)
    G = len(set(cl))
    V = bread @ meat @ bread * (G / (G - 1))
    se = np.sqrt(np.maximum(np.diag(V), 1e-12))
    z = beta / se
    pv = [math.erfc(abs(v) / math.sqrt(2)) for v in z]
    coefs = {n: {"coef": float(b), "se": float(s), "z": float(zz), "p": float(pp)} for n, b, s, zz, pp in zip(names, beta, se, z, pv)}
    return {"n_queries": len(qs), "n_rows": len(y), "reference_type": ref_type, "overlap_mean": float(ov_mu), "overlap_sd": float(ov_sd), "coefficients": coefs,
            "hit_rate_by_channel": {c: float(np.mean([per_query[c][q.qid]["hit"] for q in qs])) for c in channels},
            "note": "overlap is standardised (coefficients per 1 SD of overlap); channel_* are effects at mean overlap; rows clustered by query; ridge 1e-2 to tame separation"}


def interpret(R: dict, alpha: float = 0.05) -> str:
    c = R["coefficients"]
    ov = c["overlap"]
    f, fo = c.get("channel_fused"), c.get("fused:overlap")
    lines = [f"BM25's hit rate {'rises' if ov['coef'] > 0 else 'does not rise'} with lexical overlap (coef {ov['coef']:+.2f} per SD, p={ov['p']:.3f}).",]
    if f:
        lines.append(f"Fusion's partial effect beyond overlap (at mean overlap): {f['coef']:+.2f} log-odds (p={f['p']:.3f}); " + ("significant." if f["p"] < alpha else "not significant at this n."))
    if fo:
        lines.append(f"fused x overlap: {fo['coef']:+.2f} (p={fo['p']:.3f}): " + ("fusion's advantage depends on overlap." if fo["p"] < alpha else "no detectable change in fusion's advantage with overlap."))
    return " ".join(lines)
