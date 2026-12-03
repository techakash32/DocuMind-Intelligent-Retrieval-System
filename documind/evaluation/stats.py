"""Statistics for small-n evaluation.

* wilson            interval for proportions (hit rate, abstention rate); correct at the edges, unlike normal/bootstrap
* paired_bootstrap  mean paired difference, CI, two-sided p, effect size (Cohen's d_z), wins/losses
* mcnemar_exact     exact test for *binary* paired outcomes (the right test for hit@k / complete@k comparisons)
* holm              multiple-comparison correction: a table of ablations is a family of tests
* cohens_kappa      chance-corrected agreement (unweighted / linear / quadratic) with bootstrap CI
"""
from __future__ import annotations

import math

import numpy as np


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    """(p_hat, lo, hi). Wilson score interval."""
    if n == 0:
        return (float("nan"),) * 3
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, max(0.0, centre - half), min(1.0, centre + half)


def paired_bootstrap(a, b, n_boot: int = 10000, seed: int = 0) -> dict:
    """Paired comparison of two systems on the same queries (a minus b)."""
    d = np.asarray(list(a), dtype=float) - np.asarray(list(b), dtype=float)
    n = len(d)
    if n == 0:
        return {"n": 0}
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, n, size=(n_boot, n))].mean(axis=1)
    # two-sided p from the bootstrap distribution of the mean difference (with +1 smoothing)
    p = min(1.0, 2 * (min((means <= 0).sum(), (means >= 0).sum()) + 1) / (n_boot + 1))
    sd = d.std(ddof=1) if n > 1 else 0.0
    return {
        "n": n, "mean_diff": float(d.mean()), "lo": float(np.quantile(means, 0.025)), "hi": float(np.quantile(means, 0.975)),
        "p": float(p), "dz": float(d.mean() / sd) if sd > 0 else float("nan"),
        "wins": int((d > 0).sum()), "losses": int((d < 0).sum()), "ties": int((d == 0).sum()),
    }


def mcnemar_exact(a, b) -> dict:
    """Exact McNemar on paired binary outcomes. b01 = only-b-correct, b10 = only-a-correct."""
    a = np.asarray(list(a), dtype=bool)
    b = np.asarray(list(b), dtype=bool)
    only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
    m = only_a + only_b
    if m == 0:
        return {"n": len(a), "only_a": 0, "only_b": 0, "p": 1.0, "diff": 0.0}
    k = min(only_a, only_b)
    p = min(1.0, 2 * sum(math.comb(m, i) for i in range(k + 1)) * 0.5 ** m)
    return {"n": len(a), "only_a": only_a, "only_b": only_b, "p": float(p), "diff": float((a.mean() - b.mean()))}


def holm(pvals: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values (same order as input)."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvals[i]))
        adj[i] = running
    return adj


def cohens_kappa(y1, y2, labels: list, weights: str | None = None) -> dict:
    """Cohen's kappa between two raters. ``weights``: None | 'linear' | 'quadratic' (ordinal labels,
    in the order given). Returns kappa, observed agreement, confusion matrix, bootstrap 95% CI."""
    y1, y2 = list(y1), list(y2)
    idx = {l: i for i, l in enumerate(labels)}
    k = len(labels)
    conf = np.zeros((k, k), dtype=float)
    for a, b in zip(y1, y2):
        conf[idx[a], idx[b]] += 1

    def kappa_from(c):
        n = c.sum()
        if n == 0:
            return float("nan")
        i, j = np.indices(c.shape)
        w = (i != j).astype(float) if weights is None else (np.abs(i - j) / max(k - 1, 1)) ** (1 if weights == "linear" else 2)
        exp = np.outer(c.sum(1), c.sum(0)) / n
        den = (w * exp).sum()
        return float(1 - (w * c).sum() / den) if den > 0 else float("nan")

    rng = np.random.default_rng(0)
    n = len(y1)
    boots = []
    arr1, arr2 = np.array([idx[x] for x in y1]), np.array([idx[x] for x in y2])
    for _ in range(2000):
        s = rng.integers(0, n, n)
        c = np.zeros((k, k))
        np.add.at(c, (arr1[s], arr2[s]), 1)
        v = kappa_from(c)
        if not math.isnan(v):
            boots.append(v)
    return {
        "kappa": kappa_from(conf), "agreement": float(np.trace(conf) / max(conf.sum(), 1)),
        "confusion": conf.astype(int).tolist(), "labels": labels, "weights": weights, "n": n,
        "ci": (float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))) if boots else (float("nan"), float("nan")),
    }
