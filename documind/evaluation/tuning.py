"""Fusion tuning with nested cross-validation, DEV split only.

Candidates: global channel weights + RRF k (+ min-max), and a query-type ROUTER (separate weights for
visual-intent and text queries). Per-query channel rankings are computed once; each candidate is then just a cheap re-fusion.

Nested CV: outer K folds over dev. In each fold the grid is searched on the outer-TRAIN queries only and the winner is scored on the
untouched outer-TEST queries; pooling those outer-test scores gives an honest estimate of "tune, then deploy". (Candidates have no fitted
parameters, so a second CV layer inside would equal plain training-score argmax and add only noise; the outer loop is what removes the
optimism.) Selection frequency across folds shows how stable the choice is. The final config = argmax over all of dev.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

from documind.evaluation.benchmark import EvidenceResolver, Query
from documind.evaluation.prereg import VISUAL_LEXICON
from documind.evaluation.stats import mcnemar_exact, wilson
from documind.retrieval.fusion import minmax_fusion, rrf
from documind.retrieval.retriever import ALL_CHANNELS, Retriever, RetrieverConfig, is_visual_query


@dataclass
class Pool:
    qid: str
    group: str
    lists: dict
    rel: set
    items: list
    visual: bool
    type: str = ""


def build_pools(retr: Retriever, queries: list[Query], res: EvidenceResolver, channels, depth: int = 50) -> list[Pool]:
    ix, pools = retr.index, []
    for q in queries:
        if not q.answerable:
            continue
        lists = {c: retr.channel_search(q.question, c, depth) for c in channels}
        cand = {i for v in lists.values() for i, _ in v}
        items = [{i for i in cand if res.covers(ix.chunks[i], it)} for it in q.evidence]
        pools.append(Pool(q.qid, q.group, lists, set().union(*items) if items else set(), items, is_visual_query(q.question, VISUAL_LEXICON), q.type))
    return pools


def fuse(pool: Pool, cfg: RetrieverConfig) -> list[int]:
    lists = {c: v for c, v in pool.lists.items() if c in cfg.channels}
    if cfg.fusion == "router":
        w = cfg.router["visual"] if pool.visual else cfg.router["text"]
        return [i for i, _ in rrf({c: [i for i, _ in v] for c, v in lists.items()}, cfg.rrf_k, w)]
    if cfg.fusion == "minmax":
        return [i for i, _ in minmax_fusion(lists, cfg.weights)]
    return [i for i, _ in rrf({c: [i for i, _ in v] for c, v in lists.items()}, cfg.rrf_k, cfg.weights)]


def score(pool: Pool, cfg: RetrieverConfig, k: int = 5) -> tuple[bool, bool, float]:
    top = fuse(pool, cfg)[:k]
    s = set(top)
    rr = next((1 / (r + 1) for r, i in enumerate(top) if i in pool.rel), 0.0)
    return bool(s & pool.rel), all(it & s for it in pool.items), rr


def default_config(channels) -> RetrieverConfig:
    return RetrieverConfig(channels=tuple(channels))


def global_grid(channels) -> list[RetrieverConfig]:
    has_clip = "clip" in channels
    wd, wc = (0.5, 1.0, 2.0), ((0.0, 0.25, 0.5, 1.0, 2.0, 4.0) if has_clip else (0.0,))
    grid = [default_config(channels)]  # default FIRST so ties resolve to the untuned config
    for k in (60, 10, 30, 100):
        for d in wd:
            for c in wc:
                w = {"bm25": 1.0, "dense": d, **({"clip": c} if has_clip else {})}
                cfg = RetrieverConfig(channels=tuple(channels), rrf_k=k, weights=w)
                if k != 60 or d != 1.0 or c != 1.0:
                    grid.append(cfg)
    for d in wd:
        for c in wc:
            grid.append(RetrieverConfig(channels=tuple(channels), fusion="minmax", weights={"bm25": 1.0, "dense": d, **({"clip": c} if has_clip else {})}))
    return grid


def router_grid(channels) -> list[RetrieverConfig]:
    if "clip" not in channels:
        return []
    out = []
    for vd in (0.5, 1.0):
        for vc in (1.0, 2.0, 4.0, 8.0):
            for td in (0.5, 1.0, 2.0):
                for tc in (0.0, 0.25):
                    out.append(RetrieverConfig(channels=tuple(channels), fusion="router", rrf_k=60,
                                               router={"lexicon": VISUAL_LEXICON, "visual": {"bm25": 1.0, "dense": vd, "clip": vc}, "text": {"bm25": 1.0, "dense": td, "clip": tc}}))
    return out


def _obj(pools, cfg, k):
    sc = [score(p, cfg, k) for p in pools]
    return sum(h for h, _, _ in sc) / max(len(sc), 1) + 1e-3 * sum(r for _, _, r in sc) / max(len(sc), 1)


def _argmax(pools, grid, k):
    best, best_v = grid[0], -1.0
    for cfg in grid:
        v = _obj(pools, cfg, k)
        if v > best_v + 1e-12:  # strict: earlier (simpler) configs win ties
            best, best_v = cfg, v
    return best


def nested_cv(pools: list[Pool], grid: list[RetrieverConfig], default: RetrieverConfig, k: int = 5, folds: int = 5, seed: int = 0) -> dict:
    order = sorted(range(len(pools)), key=lambda i: (pools[i].group, pools[i].qid))
    rng = random.Random(seed)
    by_group: dict[str, list[int]] = {}
    for i in order:
        by_group.setdefault(pools[i].group, []).append(i)
    fold_of = {}
    for g in sorted(by_group):  # stratified assignment by group
        idx = by_group[g][:]
        rng.shuffle(idx)
        for j, i in enumerate(idx):
            fold_of[i] = j % folds
    tuned_hits, default_hits, chosen = {}, {}, []
    for f in range(folds):
        train = [pools[i] for i in range(len(pools)) if fold_of[i] != f]
        test = [i for i in range(len(pools)) if fold_of[i] == f]
        cfg = _argmax(train, grid, k)
        chosen.append(cfg.label() + " " + str(cfg.weights or cfg.router.get("visual")))
        for i in test:
            tuned_hits[pools[i].qid] = score(pools[i], cfg, k)[0]
            default_hits[pools[i].qid] = score(pools[i], default, k)[0]
    ids = sorted(tuned_hits)
    t, d = [tuned_hits[i] for i in ids], [default_hits[i] for i in ids]
    p, lo, hi = wilson(sum(t), len(t))
    mc = mcnemar_exact(t, d)
    return {"n": len(ids), "hits": {i: bool(tuned_hits[i]) for i in ids}, "tuned_hit": {"mean": p, "lo": lo, "hi": hi}, "default_hit": sum(d) / len(d), "gain_vs_default_pts": 100 * mc["diff"],
            "only_tuned": mc["only_a"], "only_default": mc["only_b"], "p_vs_default": mc["p"], "selected_per_fold": chosen,
            "selection_stable": len(set(chosen)) == 1}


def tune(pools: list[Pool], channels, k: int = 5, folds: int = 5, seed: int = 0) -> dict:
    default = default_config(channels)
    out = {"k": k, "folds": folds, "n_dev_answerable": len(pools), "default": default.to_json(), "default_dev_hit": sum(score(p, default, k)[0] for p in pools) / max(len(pools), 1)}
    for name, grid in (("global", global_grid(channels)), ("router", router_grid(channels))):
        if not grid:
            continue
        final = _argmax(pools, grid, k)
        out[name] = {"grid_size": len(grid), "final_config": final.to_json(), "final_dev_hit": sum(score(p, final, k)[0] for p in pools) / len(pools),
                     "nested": nested_cv(pools, grid, default, k, folds, seed),
                     "full_grid": [{"config": g.label() + " " + str(g.weights or g.router.get("visual")), "dev_hit": round(_obj(pools, g, k), 4)} for g in grid]}
    return out


# ------------------------------------------------------------------- query-type-out cross-validation
def qto_cv(pools: list[Pool], channels, k: int = 5) -> dict:
    """Leave ONE QUERY TYPE out: tune on the other types, evaluate on the held-out type. If tuned fusion still beats the best single channel on
    a type it never saw, the gain is not an artefact of type-specific structure. Best single channel is also chosen on the training types only."""
    grid = global_grid(channels)
    singles = [RetrieverConfig(channels=(c,)) for c in channels]
    default = default_config(channels)
    types = sorted({p.type for p in pools})
    rows, tuned, single, dflt = {}, {}, {}, {}
    for t in types:
        train, test = [p for p in pools if p.type != t], [p for p in pools if p.type == t]
        if not train or not test:
            continue
        cfg, bs = _argmax(train, grid, k), _argmax(train, singles, k)
        for p in test:
            tuned[p.qid], single[p.qid], dflt[p.qid] = score(p, cfg, k)[0], score(p, bs, k)[0], score(p, default, k)[0]
        m = lambda d: sum(d[p.qid] for p in test) / len(test)
        rows[t] = {"n": len(test), "tuned": m(tuned), "best_single": m(single), "default": m(dflt),
                   "tuned_cfg": cfg.label() + " " + str(cfg.weights), "best_single_cfg": bs.label()}
    ids = sorted(tuned)
    out = {"k": k, "types": rows, "n": len(ids)}
    for name, other in (("tuned_vs_best_single", single), ("tuned_vs_default", dflt)):
        a, b = [tuned[i] for i in ids], [other[i] for i in ids]
        mc = mcnemar_exact(a, b)
        from documind.evaluation.stats import paired_bootstrap

        bs_ = paired_bootstrap(a, b)
        out[name] = {"diff_pts": 100 * mc["diff"], "lo": 100 * bs_["lo"], "hi": 100 * bs_["hi"], "p": mc["p"], "only_tuned": mc["only_a"], "only_other": mc["only_b"]}
    out["types_where_tuned_beats_best_single"] = sum(1 for r in rows.values() if r["tuned"] > r["best_single"])
    out["types_where_tuned_ties"] = sum(1 for r in rows.values() if r["tuned"] == r["best_single"])
    out["distinct_configs_chosen"] = len({r["tuned_cfg"] for r in rows.values()})
    out["type_specific"] = out["distinct_configs_chosen"] > 1
    return out


# ------------------------------------------------------------------------------- router adoption rule
def router_vs_global(res: dict, pools: list[Pool] | None = None, margin_pts: float = 3.0) -> dict | None:
    """Paired comparison of the nested-CV held-out hits of the router and the tuned global config (same folds, same queries)."""
    if "router" not in res or "global" not in res:
        return None
    from documind.evaluation.power import mde
    from documind.evaluation.stats import paired_bootstrap

    hr, hg = res["router"]["nested"]["hits"], res["global"]["nested"]["hits"]
    ids = sorted(set(hr) & set(hg))
    a, b = [hr[i] for i in ids], [hg[i] for i in ids]
    mc, bs = mcnemar_exact(a, b), paired_bootstrap(a, b)
    routed_share = (sum(p.visual for p in pools) / len(pools)) if pools else None
    return {"n": len(ids), "diff_pts": 100 * mc["diff"], "lo": 100 * bs["lo"], "hi": 100 * bs["hi"], "p": mc["p"], "only_router": mc["only_a"], "only_global": mc["only_b"],
            "margin_pts": margin_pts, "routed_share": routed_share, "mde_pts_at_routed_share": (100 * m if (m := mde(len(ids), max(routed_share, 0.02))) else None) if routed_share else None}


def router_adoption(res: dict, h2b_status: str, floor: dict, margin_pts: float = 3.0, alpha: float = 0.05) -> dict:
    """The pre-registered rule. The router is adopted iff ALL conditions hold; every failed condition is listed. A tie or a one-query edge never adopts."""
    rg = res.get("router_vs_global")
    conds = {
        "H2b_passed": h2b_status == "PASS",
        "recall_floor_met_on_visual_only": bool(floor.get("ok")),
        "beats_tuned_global_by_margin": bool(rg and rg["diff_pts"] >= margin_pts),
        "paired_test_significant": bool(rg and rg["p"] < alpha),
    }
    reasons = []
    if not conds["H2b_passed"]:
        reasons.append(f"H2b {h2b_status}")
    if not conds["recall_floor_met_on_visual_only"]:
        reasons.append(floor.get("reason") or "recall floor not met")
    if rg is None:
        reasons.append("no router grid (no CLIP channel)")
    else:
        if not conds["beats_tuned_global_by_margin"]:
            reasons.append(f"router - global = {rg['diff_pts']:+.1f} pts < margin {margin_pts:.1f}")
        if not conds["paired_test_significant"]:
            reasons.append(f"paired p={rg['p']:.3f} >= {alpha}")
    adopted = all(conds.values())
    return {"adopted": adopted, "conditions": conds, "reasons": reasons or ["all conditions met"], "floor": floor, "router_vs_global": rg}
