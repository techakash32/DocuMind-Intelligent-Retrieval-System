"""Canary -> `report build` end-to-end smoke.

The canary proves that each REAL component works; it does not prove that a REAL trace survives the rest of the toolchain. Phases 4 and 5 rehearsed the analysis,
judge sheet and report builder on stand-in traces, so the first real trace may carry a value the builder never saw (NaN, None, a missing field, a new answer shape).
This pushes the canary's own queries, answered by the real stack, through the SAME writers and the SAME report builder a real run uses
(`write_run_artifacts`, `analyze`, `sample_for_human`, `build_portfolio`), and fails the canary on any crash, schema problem or placeholder number.
It uses only the canary corpus: no bench/, no dev/test, no ledger.
"""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

from documind.canary import CANARY_FACT, CheckResult
from documind.evaluation.benchmark import Query

BASE_FIELDS = {"qid": str, "type": str, "split": str, "question": str, "answerable": bool, "k": int, "stage": str, "abstained": bool, "abstain_reason": str,
               "citations": list, "warnings": list, "gate_score": (int, float), "timings": dict, "candidate_ids": list, "context_ids": list, "channel_top": dict,
               "features": dict, "config": str, "elapsed_s": (int, float)}
_PLACEHOLDER = re.compile(r"\{\{|\}\}|\bnan\b|\binf\b|\bNone\b|Traceback", re.I)


def canary_queries() -> list[Query]:
    txt = [{"doc": "canary.md", "kind": "text", "quotes": [CANARY_FACT]}]
    g = lambda *xs: {"kind": "groups", "groups": [[x] for x in xs]}
    return [
        Query("c1_text", "factoid_text", "How often does the canary service restart?", True, txt, g("7"), split="test"),
        Query("c2_image", "visual_screenshot", "What number is printed in the canary stamp image?", True,
              [{"doc": "canary.md", "kind": "image", "image": "canary_stamp.png", "needs": ["42"]}], g("42"), split="test", group="visual_only"),
        Query("c3_chart", "visual_chart", "Which region is highest in the canary chart?", True,
              [{"doc": "canary.md", "kind": "image", "image": "canary_chart.png", "needs": ["EMEA"]}], g("EMEA"), split="test"),
        Query("c4_unanswerable", "unanswerable", "What is the canary refund policy?", False, [], None, split="test"),
        Query("c5_citation", "factoid_text", "How often does the canary service restart?", True, txt, g("7"), split="test"),
    ]


def validate_traces(recs: list[dict]) -> list[str]:
    """Schema contract between the runner and everything downstream (analysis, judge sheet, report). Empty list = fine."""
    probs: list[str] = []
    for r in recs:
        q = r.get("qid", "?")
        for f, ty in BASE_FIELDS.items():
            if f not in r:
                probs.append(f"{q}: trace is missing `{f}`")
            elif not isinstance(r[f], ty) or (ty is int and isinstance(r[f], bool)):
                probs.append(f"{q}: `{f}` has type {type(r[f]).__name__}, expected {ty}")
        try:
            json.dumps(r, allow_nan=False)
        except ValueError as e:
            probs.append(f"{q}: not strict JSON ({e}); a NaN/inf score reached the trace")
        if r.get("stage") == "full":
            if not isinstance(r.get("answer"), str):
                probs.append(f"{q}: full-stage trace has no answer string")
            if not r.get("abstained"):
                if not isinstance(r.get("cited_texts"), dict):
                    probs.append(f"{q}: answered trace has no `cited_texts` (the judge sheet needs it)")
                if not isinstance(r.get("rule"), dict) or set(r["rule"]) != {"answer", "citations"}:
                    probs.append(f"{q}: answered trace has no usable `rule` grade")
                missing = [c for c in r.get("citations", []) if c not in r.get("candidate_ids", [])]
                if missing:
                    probs.append(f"{q}: cited chunk ids {missing} are not among the candidates")
    return probs


def report_smoke(dm, index, vis, root: Path, meta: dict) -> CheckResult:
    """Run the canary queries through the real stack, then through analysis, the judge-sheet sampler and `build_portfolio`."""
    from documind.evaluation.judge import sample_for_human
    from documind.evaluation.prereg import HYPOTHESES
    from documind.evaluation.report_build import ORDER, ReportError, build_portfolio
    from documind.evaluation.runner import run_benchmark
    from documind.evaluation.runs import write_run_artifacts

    out = Path(root) / "smoke"
    shutil.rmtree(out, ignore_errors=True)
    run_dir = out / "test_real"  # the layout `report build --runs` expects
    qs = canary_queries()
    failures: list[dict] = []
    recs = run_benchmark(qs, dm, run_dir / "traces.jsonl", k=meta.get("k", 5), generate=True, resume=False, log=lambda *_: None,
                         max_consecutive_failures=len(qs) + 1, failures=failures)
    if failures:
        return CheckResult("report_build_smoke", False, f"{len(failures)} canary quer{'y' if len(failures) == 1 else 'ies'} raised in the real run loop: " + "; ".join(f"{f['qid']}: {f['error']}" for f in failures[:3]))
    probs = validate_traces(recs)
    if probs:
        return CheckResult("report_build_smoke", False, "real traces violate the trace schema the toolchain expects: " + "; ".join(probs[:4]) + (" ..." if len(probs) > 4 else ""), detail={"problems": probs})
    write_run_artifacts(run_dir, recs, qs, index, vis, dict(meta), "test")
    blind, key = sample_for_human(recs, qs, n=5)
    if any(set(b) != set(blind[0]) for b in blind) or len(blind) != len(key):
        return CheckResult("report_build_smoke", False, "the judge-sheet sampler produced inconsistent rows from real traces")
    none = out / "absent"  # no seal, split, ledger or prereg in the canary: the report must degrade to NOT RUN / EXPLORATORY, not crash
    try:
        md = build_portfolio(out, none / "PREREG.md", none / "seal.json", none / "split.json", none / "ledger.jsonl", [], allow_stub=bool(meta.get("stub_models")), draft=True, exploratory=True)
    except Exception as exc:  # noqa: BLE001 - any crash IS the finding
        return CheckResult("report_build_smoke", False, f"`report build` crashed on a real trace: {type(exc).__name__}: {exc}")
    (out / "PORTFOLIO_SMOKE.md").write_text(md, encoding="utf-8")
    bad = sorted({m.group(0) for m in _PLACEHOLDER.finditer(md)})
    not_run = sum(1 for ln in md.splitlines() if ln.startswith("| H") and "NOT RUN" in ln)
    problems = []
    if bad:
        problems.append(f"placeholder/non-numeric tokens in the report: {bad}")
    if not_run != len(ORDER):
        problems.append(f"expected {len(ORDER)} NOT RUN rows (no verdict artifacts exist in the canary), found {not_run}")
    if "## Held-out test split" not in md or "evidence hit@k" not in md:
        problems.append("the held-out metrics table is missing")
    if not any(ln.startswith("> ") and "DRAFT" in ln for ln in md.splitlines()):
        problems.append("the generated pitch is missing or not stamped DRAFT")
    if len(HYPOTHESES) < len(ORDER) - 1:
        problems.append("hypothesis list and report order disagree")
    if problems:
        return CheckResult("report_build_smoke", False, "; ".join(problems) + f" (see {out / 'PORTFOLIO_SMOKE.md'})")
    return CheckResult("report_build_smoke", True, f"{len(recs)} real traces -> analysis -> judge sampler -> report: {not_run} NOT RUN rows, no placeholders (see {out / 'PORTFOLIO_SMOKE.md'})")
