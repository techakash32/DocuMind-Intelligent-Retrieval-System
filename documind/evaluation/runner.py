"""Run a benchmark against a DocuMind system and write one trace record per query (JSONL).

Traces hold everything needed to re-diagnose a run offline (ranked candidates, per-channel
rankings, gate decision, answer, citations), so analysis never needs the models again.
Runs are resumable: finished qids in an existing trace file are skipped.

Failure policy (a real run is an hour of model calls; one timeout must not kill it, and must not vanish either):
  * a query that raises is LOGGED to <out>/failures.jsonl (qid, error, attempt) and the run CONTINUES; its trace is not written;
  * resume skips only queries with a successful trace, so every failed query is RE-ATTEMPTED automatically;
  * `max_consecutive_failures` in a row means the stack is down (Ollama stopped, model unloaded): the run aborts instead of burning a timeout per query;
  * a half-written last line (process killed mid-write) is dropped on resume, not fatal;
  * failures.jsonl always lists exactly the queries still missing; it is deleted when none are.
"""
from __future__ import annotations

import json
import time
import datetime
from pathlib import Path

from documind.evaluation.benchmark import Query
from documind.pipeline import DocuMind

CHANNEL_DEPTH = 20


class RunAborted(RuntimeError):
    pass


def run_query(q: Query, dm: DocuMind, k: int, depth: int, generate: bool) -> dict:
    t0 = time.perf_counter()
    if generate:
        ans, res = dm.ask(q.question, k=k, depth=depth)
        rec = {"answer": ans.answer, "abstained": ans.abstained, "abstain_reason": ans.abstain_reason,
               "citations": [c["chunk_id"] for c in ans.citations], "warnings": ans.warnings,
               "gate_score": ans.gate_score, "timings": ans.timings,
               "cited_texts": {c["chunk_id"]: dm.chunk_text(c["chunk_id"]) for c in ans.citations}}
    else:
        res = dm.retriever.retrieve(q.question, depth=max(depth, k))
        gd = dm.gate.decide(res.features)
        rec = {"answer": None, "abstained": bool(gd.abstain or not res.hits), "abstain_reason": "gate" if gd.abstain else "",
               "citations": [], "warnings": [], "gate_score": round(gd.score, 4), "timings": {}}
    if generate and not rec["abstained"]:
        from documind.evaluation.benchmark import EvidenceResolver
        from documind.evaluation.judge import rule_labels

        if not hasattr(dm, "_resolver"):
            dm._resolver = EvidenceResolver(dm.index.docs)
            dm._by = {c.chunk_id: c for c in dm.index.chunks}
        rec["rule"] = rule_labels(rec, q, dm._resolver, dm._by)  # rule-based grade, stored for judge comparison
    ix = dm.index.chunks
    rec.update(
        qid=q.qid, type=q.type, split=q.split, question=q.question, answerable=q.answerable, k=k,
        stage="full" if generate else "retrieval",
        candidate_ids=[h.chunk.chunk_id for h in res.hits],
        context_ids=[h.chunk.chunk_id for h in res.hits[:k]],
        channel_top={c: [ix[i].chunk_id for i, _ in v[:CHANNEL_DEPTH]] for c, v in res.channel_lists.items()},
        features={a: round(float(b), 4) for a, b in res.features.items()},
        config=dm.retriever.config.label(), elapsed_s=round(time.perf_counter() - t0, 3),
    )
    return rec


def run_benchmark(queries: list[Query], dm: DocuMind, out_path: Path, k: int = 5, depth: int = 30,
                  generate: bool = False, resume: bool = True, log=print, max_consecutive_failures: int = 5, failures: list | None = None) -> list[dict]:
    """Returns the successful records in query order. ``failures`` (if given) is filled with the failure records still outstanding."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fpath = out_path.parent / "failures.jsonl"
    stage = "full" if generate else "retrieval"
    done: dict[str, dict] = {}
    if resume and out_path.exists():
        lines = out_path.read_text(encoding="utf-8").splitlines()
        keep: list[str] = []
        for n, ln in enumerate(lines):
            if not ln.strip():
                continue
            try:
                r = json.loads(ln)
            except json.JSONDecodeError:
                if n == len(lines) - 1:  # truncated final write: drop it, re-run that query
                    log("  [resume] dropped a half-written last trace line; that query will be re-run")
                    continue
                raise
            keep.append(ln)
            if r.get("stage") == stage and r.get("k") == k:
                done[r["qid"]] = r
        if len(keep) != len([x for x in lines if x.strip()]):
            out_path.write_text("\n".join(keep) + ("\n" if keep else ""), encoding="utf-8")
    elif out_path.exists():
        out_path.unlink()
    prior_attempts: dict[str, int] = {}
    if fpath.exists():
        for ln in fpath.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                f_ = json.loads(ln)
                prior_attempts[f_["qid"]] = f_.get("attempt", 1)
    failed: dict[str, dict] = {}
    consecutive = 0
    aborted = None
    mode = "a" if done else "w"
    with out_path.open(mode, encoding="utf-8") as f:
        for i, q in enumerate(queries, 1):
            if q.qid in done:
                continue
            try:
                rec = run_query(q, dm, k, depth, generate)
            except Exception as exc:  # noqa: BLE001 - log-and-continue: one bad query must not kill the run
                consecutive += 1
                failed[q.qid] = {"qid": q.qid, "type": q.type, "split": q.split, "stage": stage, "error": f"{type(exc).__name__}: {str(exc)[:300]}",
                                 "attempt": prior_attempts.get(q.qid, 0) + 1, "ts": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")}
                log(f"  [FAILED] {q.qid} ({i}/{len(queries)}): {failed[q.qid]['error']}; continuing (re-run the same command to retry failed queries)")
                if consecutive >= max_consecutive_failures:
                    aborted = f"{consecutive} consecutive failures (last: {failed[q.qid]['error']}); the stack looks down (is Ollama running, is the model loaded? `ollama ps`)"
                    break
                continue
            consecutive = 0
            done[q.qid] = rec
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if generate and i % 10 == 0:
                log(f"  {i}/{len(queries)} queries ({rec['elapsed_s']}s last)")
    # failures.jsonl = exactly the queries still missing (attempted-and-failed this time; never-reached ones on an abort are simply absent)
    if failed:
        fpath.write_text("".join(json.dumps(v, ensure_ascii=False) + "\n" for v in failed.values()), encoding="utf-8")
    elif fpath.exists():
        fpath.unlink()
    if failures is not None:
        failures.extend(failed.values())
    if aborted:
        raise RunAborted(aborted + f". {len(done)} traces are saved; re-run the same command to resume.")
    return [done[q.qid] for q in queries if q.qid in done]
