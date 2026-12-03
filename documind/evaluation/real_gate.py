"""The pre-test-run gate: the one test pass may not be spent until every precondition for a REAL run holds.

This is not new capability; it makes the "run, don't build more" rule mechanical. `eval run --split test` with real models refuses while it is closed, and
`documind gate-check` lists exactly what is missing.

The order is enforced, not just suggested:  canary (real, with the report-build smoke) -> lock-models -> real dev run -> `bench seal` -> test run.
The seal RECORDS (at the moment it is written) that a real canary passed, that models.lock.json existed (and its hash), and that a real dev run existed;
the gate refuses a seal that was written earlier than any of these, so the sealed pre-registration always refers to the locked model revisions.
"""
from __future__ import annotations

import json
from pathlib import Path

from documind.evaluation.report_build import integrity
from documind.evaluation.split import read_ledger

SMOKE_CHECK = "report_build_smoke"


def canary_state(canary: Path = Path("canary/canary_report.json")) -> dict:
    """{'exists','passed','real','smoke'} for a canary report."""
    if not Path(canary).exists():
        return {"exists": False, "passed": False, "real": False, "smoke": False}
    c = json.loads(Path(canary).read_text(encoding="utf-8"))
    return {"exists": True, "passed": bool(c.get("passed")), "real": not (c.get("models") or {}).get("stub", True),
            "smoke": any(x.get("name") == SMOKE_CHECK and x.get("ok") for x in c.get("checks", []))}


def real_dev_run_exists(reports: Path = Path("reports")) -> bool:
    for p in Path(reports).glob("*/run_meta.json") if Path(reports).exists() else []:
        try:
            m = json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        if m.get("split") == "dev" and not m.get("stub_models") and m.get("llm") not in (None, "retrieval-only", "extractive-baseline"):
            return True
    return False


def seal_facts(canary: Path = Path("canary/canary_report.json"), lock: Path = Path("models.lock.json"), reports: Path = Path("reports")) -> dict:
    """What is true at the moment of sealing; written into the seal and re-checked by the gate."""
    from documind.evaluation.split import sha256_file

    cs = canary_state(canary)
    locked = Path(lock).exists() and bool(json.loads(Path(lock).read_text(encoding="utf-8")))
    return {"model_lock_sha256": sha256_file(lock) if locked else None, "canary": {k: cs[k] for k in ("passed", "real", "smoke")}, "real_dev_run": real_dev_run_exists(reports)}


def check_real_gate(canary: Path = Path("canary/canary_report.json"), lock: Path = Path("models.lock.json"), reports: Path = Path("reports"),
                    prereg: Path = Path("PHASE3_PREREG.md"), seal: Path = Path("bench/prereg.lock.json"), split: Path = Path("bench/split_v1.json"),
                    ledger: Path = Path("bench/test_runs.jsonl"), bench_files: list[Path] | None = None, allow_spent: bool = False) -> list[str]:
    """``allow_spent``: an explicitly --exploratory second test run is not blocked by the spent-test-pass condition (every other precondition still applies)."""
    problems: list[str] = []
    # 1. canary: passed against REAL models and included the report-build smoke
    cs = canary_state(canary)
    if not cs["exists"]:
        problems.append("no canary report: run `documind canary --embedders real --vision vlm-structured --llm ollama ...` against real models")
    else:
        if not cs["passed"]:
            problems.append("the canary FAILED; fix its failures first (see the runbook in PHASE5.md)")
        if not cs["real"]:
            problems.append("the canary ran with stand-in components (hash/stub embedders, extractive LLM): it must pass against REAL models")
        if not cs["smoke"]:
            problems.append("the canary has no passing `report_build_smoke` check: re-run it with `--llm ollama` so its traces are pushed through the report builder")
    # 2. revisions locked (after the canary, before the seal)
    locked = Path(lock).exists() and bool(json.loads(Path(lock).read_text(encoding="utf-8")))
    if not locked:
        problems.append("models are not locked: run `documind lock-models` after the real canary and BEFORE `bench seal`")
    # 3. a real-model DEV run with a live LLM
    if not real_dev_run_exists(reports):
        problems.append("no real-model dev run with a live LLM under reports/: run `eval run --split dev --llm ollama --limit 20 --out reports/dev_real` first")
    # 4. seal intact AND written after (2) and (3)
    integ = integrity(prereg, seal, split, bench_files or [], ledger, lock=lock)
    problems += [p for p in integ["problems"] if "full test runs" not in p]
    if Path(seal).exists():
        s = json.loads(Path(seal).read_text(encoding="utf-8"))
        if not s.get("model_lock_sha256"):
            problems.append("the seal was written BEFORE `lock-models`, so the sealed pre-registration does not refer to the locked revisions: lock, then re-run `bench seal` (allowed while the test ledger is empty)")
        sc = s.get("canary") or {}
        if not (sc.get("passed") and sc.get("real") and sc.get("smoke")):
            problems.append("the seal was written before a passing REAL canary (with the report-build smoke) existed: re-run `bench seal` after the canary")
        if not s.get("real_dev_run"):
            problems.append("the seal was written before any real-model dev run existed: re-run `bench seal` after the dev run")
    # 5. the test set untouched
    n = len(read_ledger(ledger))
    if n and not allow_spent:
        problems.append(f"the test ledger already has {n} entr{'y' if n == 1 else 'ies'}: the test pass is spent")
    return problems
