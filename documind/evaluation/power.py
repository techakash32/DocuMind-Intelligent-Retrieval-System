"""Power for paired binary comparisons (exact McNemar), by simulation.

A pre-registered bar is only meaningful if the sample can detect it. For two systems scored on the same n queries:
d = share of queries where exactly one system hits (discordance), delta = difference in hit rates (A - B).
Discordant pairs split into only-A / only-B with probabilities (d+delta)/2 and (d-delta)/2.
d must be ASSUMED before seeing data; it is the least certain input, so tables are shown at several values.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np


@lru_cache(maxsize=None)
def _p(a: int, b: int) -> float:
    m = a + b
    if m == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(m, i) for i in range(min(a, b) + 1)) * 0.5 ** m)


def paired_power(n: int, d: float, delta: float, alpha: float = 0.05, sims: int = 2000, seed: int = 0) -> float:
    if delta > d:
        return float("nan")  # impossible: the gain cannot exceed the discordance
    rng = np.random.default_rng(seed)
    pa, pb = (d + delta) / 2, (d - delta) / 2
    draws = rng.multinomial(n, [pa, pb, 1 - pa - pb], size=sims)
    return float(np.mean([_p(int(a), int(b)) < alpha for a, b, _ in draws]))


def mde(n: int, d: float, power: float = 0.8, alpha: float = 0.05, sims: int = 1500) -> float | None:
    """Smallest true gain (A-B, in absolute hit-rate points) detected with the requested power; None if > d."""
    for delta in np.arange(0.02, d + 1e-9, 0.01):
        if paired_power(n, d, float(delta), alpha, sims) >= power:
            return round(float(delta), 2)
    return None


# ------------------------------------------------------------------ power for the non-McNemar hypotheses
def auc(pos, neg) -> float:
    """P(score_pos > score_neg) + 0.5 ties; positives = answerable queries (should get HIGH gate scores)."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    d = pos[:, None] - neg[None, :]
    return float(((d > 0).sum() + 0.5 * (d == 0).sum()) / d.size)


def auc_ci(pos, neg, n_boot: int = 1000, seed: int = 0) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    boots = [auc(pos[rng.integers(0, len(pos), len(pos))], neg[rng.integers(0, len(neg), len(neg))]) for _ in range(n_boot)]
    return auc(pos, neg), float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def auc_power(n_pos: int, n_neg: int, true_auc: float, pass_point: float = 0.80, pass_lo: float = 0.65, sims: int = 300, boots: int = 150, seed: int = 0) -> float:
    """P(H5' PASS): AUC >= pass_point AND bootstrap 95% lower bound >= pass_lo, under a binormal model with the given true AUC."""
    from math import sqrt

    from statistics import NormalDist

    dprime = sqrt(2) * NormalDist().inv_cdf(true_auc)
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(sims):
        pos, neg = rng.normal(0, 1, n_pos), rng.normal(-dprime, 1, n_neg)
        a, lo, _ = auc_ci(pos, neg, boots, int(rng.integers(1 << 30)))
        hits += (a >= pass_point and lo >= pass_lo)
    return hits / sims


def h3_power(n: int, true_vlm: float = 0.85, true_tess: float = 0.05, bar: float = 0.70, sims: int = 2000, seed: int = 0) -> float:
    """P(H3 PASS): VLM binding >= bar AND paired exact test vs Tesseract with Bonferroni-adjusted (x4) p < .05."""
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(sims):
        v, t = rng.random(n) < true_vlm, rng.random(n) < true_tess
        a, b = int((v & ~t).sum()), int((~v & t).sum())
        hits += (v.mean() >= bar and min(1.0, 4 * _p(a, b)) < 0.05)
    return hits / sims


def kappa_ci_pass_prob(n: int, true_kappa: float, bar: float = 0.60, sims: int = 300, boots: int = 120, seed: int = 0) -> dict:
    """P(H6 PASS) under the CI rule (bootstrap lower bound >= bar), plus P(FAIL: upper < bar). Same unweighted-kappa approximation as kappa_pass_prob."""
    rng = np.random.default_rng(seed)
    a = 1 / 3 + true_kappa * 2 / 3

    def kap(h, j):
        c = np.zeros((3, 3))
        np.add.at(c, (h, j), 1)
        po = np.trace(c) / len(h)
        pe = float((c.sum(0) / len(h) * c.sum(1) / len(h)).sum())
        return (po - pe) / (1 - pe) if pe < 1 else 1.0
    pas = fail = 0
    for _ in range(sims):
        h = rng.integers(0, 3, n)
        j = np.where(rng.random(n) < a, h, (h + rng.integers(1, 3, n)) % 3)
        bs = [kap(h[ix], j[ix]) for ix in (rng.integers(0, n, n) for _ in range(boots))]
        lo, hi = np.quantile(bs, 0.025), np.quantile(bs, 0.975)
        pas += lo >= bar
        fail += hi < bar
    return {"p_pass": pas / sims, "p_fail": fail / sims, "p_inconclusive": 1 - (pas + fail) / sims}


def auc_bar_grid(n_pos: int, n_neg: int, bars=(0.80, 0.90), true_aucs=(0.80, 0.85, 0.90, 0.95), sims: int = 100, boots: int = 80) -> dict:
    """Power of the H5' PASS rule for each (bar, true AUC). Shows the cost of raising the bar to the expected AUC: it roughly halves power there."""
    return {f"bar {b:.2f}": {f"true {t:.2f}": auc_power(n_pos, n_neg, t, pass_point=b, sims=sims, boots=boots) for t in true_aucs} for b in bars}


def kappa_pass_prob(n: int, true_kappa: float, bar: float = 0.60, sims: int = 2000, seed: int = 0) -> dict:
    """P(observed kappa >= bar) and the 95% sampling half-width of kappa, for a 3-category judge. Unweighted kappa with equal marginals is
    simulated (agreement a = 1/3 + kappa * 2/3, errors uniform over the other two labels). The REAL metric is quadratic-weighted, which is
    typically >= unweighted for ordinal errors, so this is conservative."""
    rng = np.random.default_rng(seed)
    a = 1 / 3 + true_kappa * 2 / 3
    ks = []
    for _ in range(sims):
        h = rng.integers(0, 3, n)
        same = rng.random(n) < a
        j = np.where(same, h, (h + rng.integers(1, 3, n)) % 3)
        conf = np.zeros((3, 3))
        np.add.at(conf, (h, j), 1)
        po = np.trace(conf) / n
        pe = float((conf.sum(0) / n * conf.sum(1) / n).sum())
        ks.append((po - pe) / (1 - pe) if pe < 1 else 1.0)
    ks = np.array(ks)
    return {"p_pass": float((ks >= bar).mean()), "halfwidth": float(1.96 * ks.std())}


# ------------------------------------------------------------------------------------ the pre-seal power table
DEFAULT_PLANNING_EFFECT = {"H1": 0.25, "H2": 0.05, "H2b": 0.40}  # ASSUMED true effects used for planning; set before seeing real data


def power_table(counts: dict, planning: dict | None = None, d: float = 0.4) -> list[dict]:
    """counts: n_hard (dev, paraphrase_hard answerable), n_visual (dev visual_only), n_chart (dev chart image queries),
    n_unans/n_ans (dev), n_judge (sheet size). Returns one row per hypothesis with `powered` (>= 80% at the PLANNING effect)."""
    from documind.evaluation.prereg import HYPOTHESES

    plan = {**DEFAULT_PLANNING_EFFECT, **(planning or {})}
    rows = []
    for h, n in (("H1", counts["n_hard"]), ("H2", counts["n_hard"]), ("H2b", counts["n_visual"])):
        mn, pl = HYPOTHESES[h]["min_effect"], plan.get(h, HYPOTHESES[h]["min_effect"])
        rows.append({"id": h, "n": n, "test": "paired exact McNemar", "min_effect": mn, "planning_effect": pl, "assumed_discordance": d,
                     "power_at_min": paired_power(n, d, min(mn, d)) if n else 0.0, "power_at_planning": paired_power(n, d, min(pl, d)) if n else 0.0,
                     "mde": mde(n, d) if n else None})
    p3 = h3_power(counts["n_chart"]) if counts["n_chart"] else 0.0
    rows.append({"id": "H3", "n": counts["n_chart"], "test": "VLM>=70% and paired vs Tesseract", "min_effect": 0.70, "planning_effect": 0.80,
                 "assumed_discordance": None, "power_at_min": p3, "power_at_planning": p3, "mde": None, "note": "assumes true VLM binding 0.85, Tesseract 0.05"})
    pu = counts["n_unans"]
    rows.append({"id": "H5", "n": pu, "test": "DESCRIPTIVE (no pass/fail): Wilson intervals only", "min_effect": None, "planning_effect": None, "assumed_discordance": None,
                 "power_at_min": None, "power_at_planning": None, "mde": None, "descriptive": True,
                 "note": f"n_unanswerable={pu}; a binary bar cannot be resolved (12/12 abstentions would be needed for a Wilson lower bound above 70%)"})
    rows.append({"id": "H5p", "n": pu, "test": "gate AUC >= .80 with bootstrap lower bound >= .65", "min_effect": 0.80, "planning_effect": 0.90, "assumed_discordance": None,
                 "power_at_min": auc_power(counts["n_ans"], pu, 0.80) if pu else 0.0, "power_at_planning": auc_power(counts["n_ans"], pu, 0.90) if pu else 0.0, "mde": None,
                 "note": f"n_answerable={counts['n_ans']}, n_unanswerable={pu}. Power by (bar, true AUC): " + "; ".join(f"{b}: " + ", ".join(f"{t.split()[1]}={100 * v:.0f}%" for t, v in g.items()) for b, g in auc_bar_grid(counts["n_ans"], pu).items()) if pu else ""})
    nj = counts["n_judge"]
    half = kappa_pass_prob(nj, 0.75, sims=600)["halfwidth"]
    grid = {t: kappa_ci_pass_prob(nj, t) for t in (0.60, 0.75, 0.85, 0.95)}
    rows.append({"id": "H6", "n": nj, "test": "kappa CI lower bound >= 0.60 (PASS) / upper < 0.60 (FAIL) / else INCONCLUSIVE", "min_effect": 0.60, "planning_effect": 0.85, "assumed_discordance": None,
                 "power_at_min": grid[0.60]["p_pass"], "power_at_planning": grid[0.85]["p_pass"], "mde": None,
                 "note": f"CI half-width about +/-{half:.2f} at n={nj}. P(PASS) at true kappa 0.60/0.75/0.85/0.95 = " + " / ".join(f"{100 * grid[t]['p_pass']:.0f}%" for t in grid)
                         + "; P(INCONCLUSIVE) = " + " / ".join(f"{100 * grid[t]['p_inconclusive']:.0f}%" for t in grid) + ". A merely adequate judge (kappa about 0.75) is expected to be INCONCLUSIVE; only a clearly good one passes"})
    for r in rows:
        r["powered"] = bool(r.get("descriptive") or (r["power_at_planning"] is not None and r["power_at_planning"] >= 0.8))
    return rows
