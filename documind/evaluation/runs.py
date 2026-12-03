"""The ONE place a run's artifacts (analysis.json, cost.json, run_meta.json) are written.

`eval run` and the canary's report-build smoke both call it, so the schema the report builder sees in the smoke is the schema a real run produces.
"""
from __future__ import annotations

import datetime
import json
from pathlib import Path


def write_cost(out: Path, recs, vis, index) -> dict:
    """Cost accounting: wall time, LLM tokens, VLM image cost, index storage. Makes the routing trade-off (H4) a measurement."""
    import numpy as np

    el = [r["elapsed_s"] for r in recs]
    tk = {k: sum(r.get("timings", {}).get(k, 0) for r in recs) for k in ("prompt_tokens", "output_tokens")}
    vl = [v.latency_s for v in vis.values()]
    cost = {"n_queries": len(recs), "wall_s_total": float(sum(el)), "wall_s_mean": float(np.mean(el)) if el else 0.0,
            "wall_s_p95": float(np.quantile(el, 0.95)) if el else 0.0, "llm_tokens": tk,
            "vision": {"n_images": len(vis), "latency_s_total": float(sum(vl)), "tokens_total": int(sum(v.tokens for v in vis.values()))},
            "index_bytes": int(index.text_vecs.nbytes + (index.clip_vecs.nbytes if index.clip_vecs is not None else 0) + sum(len(c.text.encode()) for c in index.chunks))}
    Path(out, "cost.json").write_text(json.dumps(cost, indent=1), encoding="utf-8")
    return cost


def finalize_meta(meta: dict, vis: dict, failures: list[dict], n_planned: int, exploratory: bool = False) -> dict:
    """Stamp everything a reviewer (or the report builder) needs to know about HOW the run was made."""
    from documind import determinism
    from documind.evaluation.prompt_seal import current_prompt_hashes

    meta["prompt_hashes"] = current_prompt_hashes()
    meta["determinism"] = determinism.run_record()
    meta["finished_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    meta["n_planned"] = n_planned
    meta["n_failed"] = len(failures)
    meta["failed_qids"] = sorted(f["qid"] for f in failures)
    meta["vision_failed"] = sum(1 for v in vis.values() if getattr(v, "error", ""))
    meta["vision_unparsed"] = sum(1 for v in vis.values() if not getattr(v, "parsed", True))
    if exploratory:
        meta["exploratory"] = True
    return meta


def write_run_artifacts(out: Path, recs: list[dict], qs: list, index, vis: dict, meta: dict, split: str, failures: list[dict] | None = None, exploratory: bool = False) -> dict:
    from documind.evaluation.analysis import analyze

    out = Path(out)
    failures = failures or []
    A = analyze(recs, qs, index, None)
    A.pop("rows")
    A["split"] = split
    if failures:
        A["incomplete"] = {"n_failed": len(failures), "qids": sorted(f["qid"] for f in failures)}
    (out / "analysis.json").write_text(json.dumps(A, indent=1), encoding="utf-8")
    write_cost(out, recs, vis, index)
    meta["split"] = split
    finalize_meta(meta, vis, failures, len(qs), exploratory)
    (out / "run_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return A
