"""Ablations (retrieval-only, so they run in seconds and need no LLM) and gate calibration."""
from __future__ import annotations

import numpy as np

from documind.evaluation.analysis import analyze
from documind.evaluation.benchmark import EvidenceResolver, Query
from documind.evaluation.metrics import retrieval_metrics
from documind.evaluation.runner import run_query
from documind.evaluation.stats import holm, mcnemar_exact, paired_bootstrap, wilson
from documind.guardrail import EvidenceGate
from documind.ingest.pipeline import build_index
from documind.pipeline import DocuMind
from documind.retrieval.retriever import ALL_CHANNELS, Retriever, RetrieverConfig


def _records(queries, dm, k):
    return [run_query(q, dm, k, 30, False) for q in queries]


def _summ(result: dict) -> dict:
    o = result["overall"]
    return {
        "hit@k": o["hit"], "complete@k": o["complete"], "precision@k": o["precision"],
        "mrr": o["mrr"], "ndcg": o["ndcg"], "doc_hit@k": o["doc_hit"],
        "by_type": {t: {"hit": v["hit"]["mean"] if "hit" in v else None, "complete": v["complete"]["mean"] if "complete" in v else None}
                    for t, v in result["by_type"].items()},
    }


def fragmentation_rate(index, queries) -> float:
    """Share of gold evidence items that no single chunk contains intact."""
    res = EvidenceResolver(index.docs)
    items = [it for q in queries for it in q.evidence]
    return sum(not res.item_exists_in_index(index.chunks, it) for it in items) / max(len(items), 1)


def chunking_ablation(docs, vision, queries, text_embedder, clip_embedder, strategies=("fixed", "semantic", "layout"),
                      sizes=(800,), k=5, retriever_config=None, log=print, use_alt=True) -> dict:
    out = {}
    for strat in strategies:
        for size in sizes:
            ix = build_index(docs, strat, text_embedder, clip_embedder, vision, size=size, overlap=int(size * 0.15), use_alt=use_alt)
            dm = DocuMind(ix, Retriever(ix, text_embedder, clip_embedder, retriever_config))
            r = analyze(_records(queries, dm, k), queries, ix)
            text_chunks = [c for c in ix.chunks if c.modality == "text"]
            entry = _summ(r)
            entry["per_query"] = {x["qid"]: [x["ret"]["hit"], x["ret"]["complete"]] for x in r["rows"] if x["answerable"]}
            entry.update(n_chunks=len(ix.chunks), mean_chars=sum(len(c.body) for c in text_chunks) / max(len(text_chunks), 1),
                         fragmentation=fragmentation_rate(ix, queries))
            out[f"{strat}@{size}"] = entry
            log(f"  {strat}@{size}: hit@{k}={entry['hit@k']['mean']:.3f} complete@{k}={entry['complete@k']['mean']:.3f} frag={entry['fragmentation']:.3f}")
    return out


def fusion_ablation(index, text_embedder, clip_embedder, queries, k=5, log=print) -> dict:
    cfgs = [RetrieverConfig(channels=(c,)) for c in ALL_CHANNELS]
    cfgs += [RetrieverConfig(channels=("bm25", "dense")), RetrieverConfig(channels=("dense", "clip")),
             RetrieverConfig(channels=("bm25", "clip")), RetrieverConfig(),
             RetrieverConfig(fusion="minmax"), RetrieverConfig(weights={"clip": 0.5}), RetrieverConfig(weights={"bm25": 2.0})]
    base = Retriever(index, text_embedder, clip_embedder)
    out = {}
    for cfg in cfgs:
        if "clip" in cfg.channels and not (index.has_clip and clip_embedder):
            continue
        dm = DocuMind(index, base.with_config(cfg))
        r = analyze(_records(queries, dm, k), queries, index)
        out[cfg.label()] = _summ(r)
        log(f"  {cfg.label():45s} hit@{k}={out[cfg.label()]['hit@k']['mean']:.3f} complete@{k}={out[cfg.label()]['complete@k']['mean']:.3f}")
    return out


def calibrate_gate(dm: DocuMind, queries: list[Query], k: int = 5) -> tuple[EvidenceGate, dict]:
    """Fit the evidence gate on the dev split, evaluate on the held-out test split."""
    feats = {q.qid: run_query(q, dm, k, 30, False)["features"] for q in queries}
    dev = [q for q in queries if q.split == "dev"]
    test = [q for q in queries if q.split == "test"]
    gate = EvidenceGate.fit([feats[q.qid] for q in dev], [int(q.answerable) for q in dev])

    def evaluate(g, qs):
        ans = [q for q in qs if q.answerable]
        un = [q for q in qs if not q.answerable]
        return {
            "abstain_on_unanswerable": sum(g.decide(feats[q.qid]).abstain for q in un) / max(len(un), 1),
            "false_abstain_on_answerable": sum(g.decide(feats[q.qid]).abstain for q in ans) / max(len(ans), 1),
            "n_unanswerable": len(un), "n_answerable": len(ans),
        }
    report = {"threshold": gate.threshold, "fit": gate.info,
              "dev_calibrated": evaluate(gate, dev), "test_calibrated": evaluate(gate, test),
              "test_uncalibrated_default": evaluate(EvidenceGate(), test)}
    return gate, report


def chunking_paired(chunk_results: dict, metric: str = "complete") -> list[dict]:
    """Paired exact tests between chunking strategies on the same queries (Holm-corrected)."""
    col = {"hit": 0, "complete": 1}[metric]
    names = list(chunk_results)
    out = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = chunk_results[names[i]]["per_query"], chunk_results[names[j]]["per_query"]
            ids = sorted(set(a) & set(b))
            va, vb = [a[q][col] for q in ids], [b[q][col] for q in ids]
            mc, bs = mcnemar_exact(va, vb), paired_bootstrap(va, vb)
            out.append({"a": names[i], "b": names[j], "metric": f"{metric}@k", "n": len(ids), "diff": mc["diff"], "ci": [bs["lo"], bs["hi"]],
                        "only_a": mc["only_a"], "only_b": mc["only_b"], "p": mc["p"], "dz": bs["dz"]})
    for r, adj in zip(out, holm([r["p"] for r in out])):
        r["p_holm"] = adj
    return out


def fusion_matrix(index, text_embedder, clip_embedder, queries, k=5, log=print) -> dict:
    """Group x channel hit@k (lexical / paraphrase_hard / visual_only / conflict  x  bm25 / dense / clip / fused),
    with Wilson CIs and paired exact tests: fused vs bm25, and fused vs the best single channel in that group."""
    cfgs = {"bm25": RetrieverConfig(channels=("bm25",)), "dense": RetrieverConfig(channels=("dense",)),
            "clip": RetrieverConfig(channels=("clip",)), "fused": RetrieverConfig()}
    if not (index.has_clip and clip_embedder):
        cfgs.pop("clip")
        log("  (no CLIP index: clip channel omitted)")
    base = Retriever(index, text_embedder, clip_embedder)
    res = EvidenceResolver(index.docs)
    per: dict[str, dict[str, dict]] = {n: {} for n in cfgs}
    ans = [q for q in queries if q.answerable]
    for n, cfg in cfgs.items():
        r = base.with_config(cfg)
        for q in ans:
            m = retrieval_metrics([h.chunk for h in r.retrieve(q.question, depth=max(30, k)).hits], q.evidence, res, k)
            per[n][q.qid] = {"hit": m["hit"], "complete": m["complete"]}
    groups = sorted({q.group for q in ans})
    matrix, paired = {}, []
    for g in groups:
        ids = [q.qid for q in ans if q.group == g]
        matrix[g] = {}
        for n in cfgs:
            for met in ("hit", "complete"):
                v = [per[n][i][met] for i in ids]
                p_, lo, hi = wilson(sum(v), len(v))
                matrix[g].setdefault(n, {"n": len(v)})[met] = {"mean": p_, "lo": lo, "hi": hi}
        singles = [n for n in cfgs if n != "fused"]
        best = max(singles, key=lambda n: matrix[g][n]["hit"]["mean"])
        for other in dict.fromkeys(["bm25", best]):
            va, vb = [per["fused"][i]["hit"] for i in ids], [per[other][i]["hit"] for i in ids]
            mc = mcnemar_exact(va, vb)
            paired.append({"group": g, "a": "fused", "b": other + (" (best single)" if other == best and other != "bm25" else ""), "metric": f"hit@{k}",
                           "n": len(ids), "diff": mc["diff"], "only_a": mc["only_a"], "only_b": mc["only_b"], "p": mc["p"]})
    for r, adj in zip(paired, holm([r["p"] for r in paired])):
        r["p_holm"] = adj
    log("  " + "  ".join(f"{g}: " + " ".join(f"{n}={100 * matrix[g][n]['hit']['mean']:.0f}%" for n in cfgs) for g in groups))
    return {"k": k, "matrix": matrix, "paired": paired, "channels": list(cfgs), "per_query": per, "qgroup": {q.qid: q.group for q in ans}}


def gate_curve(probs: list[float], answerable: list[bool], c_hall: float = 3.0, c_abs: float = 1.0) -> dict:
    """Operating curve on one split. Abstain when p < t. 'unanswerable passed' is the gate-level proxy for a hallucination
    (the LLM may still abstain later). The operating point minimises total cost = c_hall * (#unanswerable passed)
    + c_abs * (#answerable refused); ties go to the lower threshold (fewer refusals)."""
    n_a, n_u = sum(answerable), len(answerable) - sum(answerable)
    cand = sorted({0.0, 1.0001, *[round(p, 4) for p in probs]})
    curve = []
    for t in cand:
        ab = [p < t for p in probs]
        ua = sum(a for a, ans in zip(ab, answerable) if not ans)
        aa = sum(a for a, ans in zip(ab, answerable) if ans)
        curve.append({"threshold": t, "unans_abstained": ua, "ans_abstained": aa, "abstain_unanswerable": ua / max(n_u, 1),
                      "false_abstain": aa / max(n_a, 1), "cost": c_hall * (n_u - ua) + c_abs * aa})
    best = min(curve, key=lambda r: (r["cost"], r["threshold"]))
    return {"cost_ratio": {"hallucination": c_hall, "abstention": c_abs}, "curve": curve, "probs": [round(float(p), 5) for p in probs], "answerable": [bool(a) for a in answerable],
            "operating_point": {**best, "n_unanswerable": n_u, "n_answerable": n_a}}


def calibrate_gate_dev(dm: DocuMind, dev_queries: list[Query], k: int = 5, c_hall: float = 3.0, c_abs: float = 1.0):
    """Fit the evidence gate on DEV only and choose its threshold by expected cost. The test split is never read here."""
    if any(q.split != "dev" for q in dev_queries):
        raise ValueError("calibrate_gate_dev was given non-dev queries; refusing (the test split must not be used for tuning)")
    feats = [run_query(q, dm, k, 30, False)["features"] for q in dev_queries]
    gate = EvidenceGate.fit(feats, [int(q.answerable) for q in dev_queries])
    probs = [gate.prob_answerable(f) for f in feats]
    rep = gate_curve(probs, [q.answerable for q in dev_queries], c_hall, c_abs)
    gate.threshold = rep["operating_point"]["threshold"]
    return gate, rep


def chunking_answer_ablation(docs, vision, queries, text_embedder, clip_embedder, dm_factory, strategies=("fixed", "semantic", "layout"), k=5,
                             retriever_config=None, log=print) -> dict:
    """Does the chunking strategy change ANSWER quality, not just retrieval recall? ``dm_factory(index, retriever) -> DocuMind`` supplies the answerer
    (a real LLM, or the extractive baseline for plumbing). Reports answer accuracy and citation correctness per strategy plus paired exact tests
    on the same queries (Holm-adjusted across the strategy pairs). Dev split only; the gate should be permissive so abstention does not confound."""
    per, out = {}, {}
    for strat in strategies:
        ix = build_index(docs, strat, text_embedder, clip_embedder, vision)
        dm = dm_factory(ix, Retriever(ix, text_embedder, clip_embedder, retriever_config))
        recs = [run_query(q, dm, k, 30, True) for q in queries]
        r = analyze(recs, queries, ix)
        o = r["overall"]
        per[strat] = {x["qid"]: {"answer": bool(x.get("answer_correct", False)), "cite": bool(x.get("cit", {}).get("correct", False)), "hit": bool(x["ret"]["hit"])} for x in r["rows"] if x["answerable"]}
        out[strat] = {"n_chunks": len(ix.chunks), "hit": o["hit"], "answer_accuracy": o.get("answer_accuracy"), "citation_correct": o.get("citation_correct"), "taxonomy": r["taxonomy"]}
        a = o.get("answer_accuracy")
        log(f"  {strat}: hit@{k}={100 * o['hit']['mean']:.0f}%  answer acc={'n/a' if not a else str(round(100 * a['mean'])) + '%'}")
    pairs, names = [], list(per)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            ids = sorted(set(per[names[i]]) & set(per[names[j]]))
            for met in ("answer", "cite"):
                mc = mcnemar_exact([per[names[i]][q][met] for q in ids], [per[names[j]][q][met] for q in ids])
                pairs.append({"a": names[i], "b": names[j], "metric": met, "n": len(ids), "diff_pts": 100 * mc["diff"], "only_a": mc["only_a"], "only_b": mc["only_b"], "p": mc["p"]})
    for r, adj in zip(pairs, holm([r["p"] for r in pairs])):
        r["p_holm"] = adj
    return {"k": k, "strategies": out, "paired": pairs, "per_query": per}


def gate_utility(probs: list[float], answerable: list[bool], ratios=(1, 2, 3, 5, 10), reference: float = 3.0) -> dict:
    """How fragile is the cost-ratio choice? For each hallucination:abstention ratio, the cost-minimising threshold; the break-even ratios at which the
    recommended threshold changes; and the ratio interval around `reference` over which it does not. Costs are per query, so class imbalance
    (few unanswerable queries) matters: it is part of the result, not a nuisance."""
    def best(ratio):
        r = gate_curve(probs, answerable, ratio, 1.0)
        return r["operating_point"], r["curve"]
    table = []
    for ratio in ratios:
        op, _ = best(ratio)
        table.append({"ratio": ratio, "threshold": op["threshold"], "unans_abstained": op["unans_abstained"], "ans_abstained": op["ans_abstained"], "cost": op["cost"],
                      "abstain_unanswerable": op["abstain_unanswerable"], "false_abstain": op["false_abstain"]})
    grid = [round(x, 2) for x in np.arange(0.25, 20.01, 0.25)]
    thr = {g: best(g)[0]["threshold"] for g in grid}
    change = [g for a, g in zip(grid, grid[1:]) if thr[a] != thr[g]]
    ref_thr = best(reference)[0]["threshold"]
    same = [g for g in grid if thr[g] == ref_thr]
    lo = min(same) if same else None
    hi = max(same) if same else None
    return {"reference_ratio": reference, "reference_threshold": ref_thr, "table": table, "break_even_ratios": change,
            "stable_interval": [lo, hi], "n_unanswerable": len(answerable) - sum(answerable), "n_answerable": sum(answerable),
            "note": "stable_interval = contiguous-or-not ratios (grid step 0.25) at which the cost-minimising threshold equals the one at the reference ratio"}