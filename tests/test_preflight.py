"""Pre-flight hardening before the first real run: determinism, prompt seal, test-pass refusal, failure policy, n=0/1 reports, judge-sheet design."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from documind.evaluation import prereg
from documind.evaluation.benchmark import Query


# ------------------------------------------------------------------ 1. determinism
class _Resp:
    status_code = 200
    def raise_for_status(self): pass
    def json(self): return {"message": {"content": "ok"}, "prompt_eval_count": 1, "eval_count": 1}


def test_every_call_is_pinned_to_temperature_zero_with_a_seed_and_nonzero_is_refused(monkeypatch):
    from documind import determinism
    from documind.llm import OllamaClient

    sent = []
    monkeypatch.setattr("documind.llm.httpx.post", lambda url, json=None, timeout=None: sent.append(json) or _Resp())
    c = OllamaClient("http://x")
    M = [{"role": "user", "content": "hi"}]
    c.chat("m", M)
    assert sent[-1]["options"]["temperature"] == 0.0 and "seed" in sent[-1]["options"]
    with pytest.raises(ValueError, match="temperature 0"):
        c.chat("m", M, temperature=0.7)
    monkeypatch.setenv("DOCUMIND_SEED", "7")
    c.chat("m", M)
    assert sent[-1]["options"]["seed"] == 7
    assert any(d["seed"] == 7 for d in determinism.run_record()["sent"])
    assert "not bit-identical" in determinism.NOTE


# ------------------------------------------------------------------ 2. prompt seal
def test_each_sealed_prompt_is_detected_when_edited(monkeypatch):
    from documind import generation
    from documind.evaluation import judge
    from documind.evaluation.prompt_seal import JUDGE_KEYS, current_prompt_hashes, mismatches
    from documind.ingest import vision

    sealed = current_prompt_hashes()
    assert set(sealed) >= {"answerer_system_prompt", "vlm_caption_prompt", "vlm_structured_prompt", "judge_rubric", "router_lexicon", "decoding"}
    assert mismatches(sealed) == []
    for mod, attr, key in [(generation, "SYSTEM_PROMPT", "answerer_system_prompt"), (vision, "STRUCTURED_PROMPT", "vlm_structured_prompt"),
                           (vision, "VISION_PROMPT", "vlm_caption_prompt"), (judge, "RUBRIC", "judge_rubric"), (prereg, "VISUAL_LEXICON", "router_lexicon")]:
        orig = getattr(mod, attr)
        monkeypatch.setattr(mod, attr, (orig + " x") if isinstance(orig, str) else list(orig) + ["extra"])
        assert any(key in m for m in mismatches(sealed)), key
        monkeypatch.setattr(mod, attr, orig)
    monkeypatch.setenv("DOCUMIND_SEED", "99")
    assert any("decoding" in m for m in mismatches(sealed, keys=JUDGE_KEYS))     # the judge's decoding is part of what kappa measured
    assert "predates prompt sealing" in mismatches(None)[0]


def test_integrity_refuses_a_run_or_kappa_made_with_other_prompts(tmp_path):
    from test_phase4 import _sealed_repo, _integrity
    from documind.evaluation.prompt_seal import current_prompt_hashes
    from documind.evaluation.report_build import integrity

    d, bf = _sealed_repo(tmp_path, with_git=False)
    cur = current_prompt_hashes()
    args = (d / "PHASE3_PREREG.md", d / "bench/prereg.lock.json", d / "bench/split_v1.json", [bf], d / "bench/test_runs.jsonl")
    assert integrity(*args, run_meta={"prompt_hashes": cur}, kappa={"prompt_hashes": cur})["valid"]
    bad = {**cur, "vlm_structured_prompt": "0" * 64}
    r = integrity(*args, run_meta={"prompt_hashes": bad})
    assert not r["valid"] and any("TEST RUN used different prompts" in p for p in r["problems"])
    assert not integrity(*args, run_meta={"split": "test"})["valid"]                       # a run that recorded no hashes cannot be verified
    r = integrity(*args, kappa={"prompt_hashes": {**cur, "judge_rubric": "1" * 64}})
    assert any("different judge" in p for p in r["problems"])
    # a seal that predates prompt sealing is itself a problem
    s = json.loads((d / "bench/prereg.lock.json").read_text()); s.pop("prompt_hashes"); (d / "bench/prereg.lock.json").write_text(json.dumps(s))
    assert any("predates prompt sealing" in p for p in _integrity(d, bf)["problems"])


def test_lock_models_refuses_before_a_real_canary(tmp_path, monkeypatch):
    from click.testing import CliRunner
    from documind.cli import main

    monkeypatch.chdir(tmp_path)
    r = CliRunner().invoke(main, ["lock-models"])
    assert r.exit_code != 0 and "AFTER a passing REAL canary" in str(r.output) + str(r.exception)


# ------------------------------------------------------------------ 5. second test touch refuses
def test_test_pass_refusal_rules(tmp_path):
    from documind.evaluation.split import test_pass_refusal

    out = tmp_path / "t"
    one = [{"command": "eval run", "out": str(out), "ts": "t"}]
    assert test_pass_refusal(out, [], False) is None
    assert test_pass_refusal(out, one, True) is None                                  # resuming the interrupted pass is not a second touch
    assert "ONE test pass" in test_pass_refusal(out, one, False)                     # a fresh run into a new dir is
    assert test_pass_refusal(out, one + one, True) and test_pass_refusal(tmp_path / "other", one, True)
    assert test_pass_refusal(out, [{"command": "eval fusion-matrix", "out": str(out), "ts": "t"}], True)   # an ablation touch spent it too


# ------------------------------------------------------------------ 6. failure policy
def _qs(n):
    return [Query(f"q{i}", "factoid_text", "?", True, [], None) for i in range(n)]


def test_run_loop_logs_and_continues_then_resume_retries_only_failures(tmp_path, monkeypatch):
    from documind.evaluation import runner

    bad = {"q1", "q3"}
    calls = []
    def fake(q, dm, k, depth, generate):
        calls.append(q.qid)
        if q.qid in bad:
            raise TimeoutError("vlm timed out")
        return {"qid": q.qid, "stage": "full", "k": 5, "elapsed_s": 0.1}
    monkeypatch.setattr(runner, "run_query", fake)
    out = tmp_path / "traces.jsonl"
    fails: list = []
    recs = runner.run_benchmark(_qs(5), None, out, generate=True, log=lambda *_: None, failures=fails)
    assert [r["qid"] for r in recs] == ["q0", "q2", "q4"] and {f["qid"] for f in fails} == bad          # continued past both failures
    assert "TimeoutError" in fails[0]["error"] and fails[0]["attempt"] == 1
    assert len((tmp_path / "failures.jsonl").read_text().splitlines()) == 2
    bad.clear(); calls.clear()
    recs = runner.run_benchmark(_qs(5), None, out, generate=True, log=lambda *_: None)
    assert calls == ["q1", "q3"] and len(recs) == 5                                                   # resume skipped the done ones, re-attempted the failed ones
    assert not (tmp_path / "failures.jsonl").exists()                                                 # nothing outstanding -> no stale failure file


def test_run_loop_aborts_when_the_stack_is_down_and_survives_a_half_written_line(tmp_path, monkeypatch):
    from documind.evaluation import runner

    monkeypatch.setattr(runner, "run_query", lambda *a: (_ for _ in ()).throw(ConnectionError("ollama down")))
    with pytest.raises(runner.RunAborted, match="5 consecutive failures"):
        runner.run_benchmark(_qs(50), None, tmp_path / "a.jsonl", generate=True, log=lambda *_: None)
    good = {"qid": "q0", "stage": "full", "k": 5, "elapsed_s": 0.1}
    p = tmp_path / "b.jsonl"
    p.write_text(json.dumps(good) + "\n" + '{"qid": "q1", "sta')                                      # killed mid-write
    monkeypatch.setattr(runner, "run_query", lambda q, *a: {**good, "qid": q.qid})
    recs = runner.run_benchmark(_qs(3), None, p, generate=True, log=lambda *_: None)
    assert [r["qid"] for r in recs] == ["q0", "q1", "q2"]


def test_report_build_refuses_a_final_report_from_an_incomplete_run(tmp_path):
    from documind.evaluation.report_build import ReportError, build_portfolio

    runs = tmp_path / "reports"; (runs / "test_real").mkdir(parents=True)
    (runs / "test_real/run_meta.json").write_text(json.dumps({"n_failed": 2, "failed_qids": ["q1", "q3"], "split": "test"}))
    a = dict(prereg=tmp_path / "P.md", seal=tmp_path / "n.json", split=tmp_path / "s.json", ledger=tmp_path / "l.jsonl", bench_files=[])
    with pytest.raises(ReportError, match="FAILED to run"):
        build_portfolio(runs, **a, exploratory=True)
    assert "FAILED to run" in build_portfolio(runs, **a, draft=True, exploratory=True)


# ------------------------------------------------------------------ 7. n = 0 and n = 1
def _fm(n_hard, n_lex=3, n_vis=0, channels=("bm25", "dense", "clip", "fused")):
    qg = {**{f"h{i}": "paraphrase_hard" for i in range(n_hard)}, **{f"l{i}": "lexical" for i in range(n_lex)}, **{f"v{i}": "visual_only" for i in range(n_vis)}}
    return {"channels": list(channels), "qgroup": qg, "per_query": {c: {q: {"hit": hash((q, c)) % 2 == 0} for q in qg} for c in channels}}


def _vis(n):
    ids = [f"c{i}" for i in range(n)]
    return {"per_query": {"vlm-structured": {q: True for q in ids}, "tesseract": {q: False for q in ids}}, "kinds": {q: "chart" for q in ids}, "groups": {q: "revenue" for q in ids},
            "backends": {"tesseract": {"binding_ok": {"mean": 0.1}, "latency_s": {"mean": 1.0}}, "vlm-structured": {"binding_ok": {"mean": 0.9}, "latency_s": {"mean": 5.0}}}}


def _gate(nu, na):
    return {"operating_point": {"unans_abstained": 0, "n_unanswerable": nu, "ans_abstained": 0, "n_answerable": na}, "probs": [0.5] * (nu + na), "answerable": [False] * nu + [True] * na}


@pytest.mark.parametrize("name,files,absent,small", [
    ("h-n0", {"fusion_dev/fusion_matrix.json": _fm(0)}, {"H1", "H2"}, set()),
    ("h-n1", {"fusion_dev/fusion_matrix.json": _fm(1)}, set(), {"H1", "H2"}),
    ("h2b-n0", {"fusion_pixel_dev/fusion_matrix.json": _fm(0, 0, 0)}, {"H2b"}, set()),
    ("h2b-n1", {"fusion_pixel_dev/fusion_matrix.json": _fm(0, 0, 1)}, set(), {"H2b"}),
    ("h3-n0", {"vision/vision.json": _vis(0)}, {"H3"}, set()),
    ("h3-n1", {"vision/vision.json": _vis(1)}, set(), {"H3"}),
    ("h5-nun0", {"dev_real/gate_curve.json": _gate(0, 5)}, {"H5", "H5p"}, set()),
    ("h5-nun1", {"dev_real/gate_curve.json": _gate(1, 5)}, set(), {"H5p"}),
    ("h5-nans0", {"dev_real/gate_curve.json": _gate(5, 0)}, {"H5", "H5p"}, set()),
])
def test_tiny_n_never_crashes_never_fails_on_one_observation(tmp_path, name, files, absent, small):
    for f, obj in files.items():
        (tmp_path / f).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / f).write_text(json.dumps(obj))
    V = prereg.evaluate(tmp_path)                                                   # no KeyError / ZeroDivision / ValueError
    for h in absent:
        assert h not in V, h                                                        # n = 0 -> the row prints NOT RUN
    for h in small:
        assert V[h]["status"] == "INCONCLUSIVE" and V[h]["n_small"], (h, V[h]["status"])   # n = 1 -> never PASS/FAIL
    for h, v in V.items():
        prereg.sentence_for(h, v)                                                   # the sealed sentence still renders


# ------------------------------------------------------------------ 4/9. judge sheet
def _pool(n_types=9, per=8):
    qs, recs = [], []
    for t in range(n_types):
        for i in range(per):
            q = Query(f"q{t * per + i:04d}", f"type{t}", "Q?", True, [], {"kind": "groups", "groups": [["1"]]})
            qs.append(q)
            recs.append({"qid": q.qid, "type": q.type, "question": "Q?", "answer": f"a{len(recs)}", "abstained": False, "stage": "full", "citations": [], "cited_texts": {}})
    return qs, recs


def test_judge_sheet_is_stratified_blind_seeded_and_locked(tmp_path):
    from documind.evaluation.judge import sample_for_human, sheet_digest, sheet_manifest, write_sheet, read_sheet

    qs, recs = _pool()
    blind, key = sample_for_human(recs, qs, n=36, seed=3)
    man = sheet_manifest(blind, key, recs, qs, 36, 3)
    assert set(man["chosen_by_type"].values()) == {4} and man["answerable_types_with_zero_graded_rows"] == []     # equal allocation: no type gets 0
    assert blind == sample_for_human(recs, qs, n=36, seed=3)[0] and blind != sample_for_human(recs, qs, n=36, seed=4)[0]   # seeded, reproducible
    assert [r["row_id"] for r in blind] == [f"r{i:03d}" for i in range(1, 37)]
    assert not any(k in blind[0] for k in ("qid", "type", "model", "score", "channel", "judge", "rule"))
    blob = json.dumps(blind)
    assert not any(q.qid in blob for q in qs)                                                                      # qids (sequential by type) are not shown
    write_sheet(blind, tmp_path / "s.csv")
    sheet = read_sheet(tmp_path / "s.csv")
    assert sheet_digest(sheet) == man["sheet_sha256"]
    sheet[0]["answer"] = "edited"
    assert sheet_digest(sheet) != man["sheet_sha256"]                                                              # editing/dropping/reordering a row is detectable
    assert sheet_digest(list(reversed(read_sheet(tmp_path / "s.csv")))) != man["sheet_sha256"]


def test_sparse_types_give_all_they_have_and_uncovered_types_are_reported():
    from documind.evaluation.judge import sample_for_human, sheet_manifest

    qs, recs = _pool(4, 8)
    recs = [r for r in recs if not (r["type"] == "type3")] + [r for r in recs if r["type"] == "type3"][:1]
    recs = [r for r in recs if r["type"] != "type2"]                                                               # type2: everything abstained
    blind, key = sample_for_human(recs, qs, n=20, seed=0)
    man = sheet_manifest(blind, key, recs, qs, 20, 0)
    assert man["chosen_by_type"]["type3"] == 1 and man["answerable_types_with_zero_graded_rows"] == ["type2"] and len(blind) == 17


def test_calibration_reports_per_type_agreement_but_not_per_type_kappa():
    from documind.evaluation.judge import calibrate, calibration_markdown

    n = 24
    ids = [f"q{i}" for i in range(n)]
    labs = ["correct", "partial", "wrong"] * 8
    human = [{"qid": i, "human_answer": l, "human_citations": "supported"} for i, l in zip(ids, labs)]
    J = {i: {"answer": l, "citations": "supported"} for i, l in zip(ids, labs)}
    C = calibrate(human, J, {i: dict(v) for i, v in J.items()}, {i: ("a" if k % 2 else "b") for k, i in enumerate(ids)})
    md = calibration_markdown(C, "m")
    assert C["n_by_type"] == {"a": 12, "b": 12} and "by query type" in md and "NOT reported" in md and "INCONCLUSIVE" not in md.split("Observed")[1].split("\n")[0]
    assert "kappa" not in json.dumps(C["by_type"])


# ------------------------------------------------------------------ 3/10. canary smoke + runbook
def test_every_canary_check_has_a_runbook_entry():
    import re
    from documind import canary
    names = set(re.findall(r'CheckResult\(\s*"([a-z0-9_]+)"', Path(canary.__file__).read_text(encoding="utf-8")))
    names |= {"report_build_smoke"}
    assert names and names <= set(canary.RUNBOOK), sorted(names - set(canary.RUNBOOK))


def test_trace_schema_validator_catches_real_world_drift():
    from documind.evaluation.smoke import validate_traces

    good = {"qid": "q", "type": "t", "split": "test", "question": "?", "answerable": True, "k": 5, "stage": "full", "abstained": False, "abstain_reason": "", "citations": ["c1"],
            "warnings": [], "gate_score": 0.5, "timings": {}, "candidate_ids": ["c1"], "context_ids": ["c1"], "channel_top": {}, "features": {}, "config": "x", "elapsed_s": 1.0,
            "answer": "a [1]", "cited_texts": {"c1": "t"}, "rule": {"answer": "correct", "citations": "supported"}}
    assert validate_traces([good]) == []
    assert any("missing `features`" in p for p in validate_traces([{k: v for k, v in good.items() if k != "features"}]))
    assert any("strict JSON" in p for p in validate_traces([{**good, "gate_score": float("nan")}]))
    assert any("not among the candidates" in p for p in validate_traces([{**good, "citations": ["zz"]}]))
    assert any("cited_texts" in p for p in validate_traces([{k: v for k, v in good.items() if k != "cited_texts"}]))
