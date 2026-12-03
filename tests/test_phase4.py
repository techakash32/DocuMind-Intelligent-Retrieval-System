import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from documind import canary as cn
from documind.embedding import HashEmbedder, StubClipEmbedder
from documind.evaluation import prereg, power as pw
from documind.evaluation.benchmark import Query
from documind.evaluation.overlap_regression import interpret, regress
from documind.evaluation.report import build_paired_delta
from documind.evaluation.report_build import ReportError, build_portfolio, integrity
from documind.evaluation.router_audit import classifier_audit, expand_lexicon, lexicon_ablation
from documind.ingest.vision import VisionResult, parse_vision_json

ROOT = Path(__file__).resolve().parents[1]


# ============================================================================== power (pre-seal)
def test_auc_basics_and_ci():
    assert pw.auc([0.9, 0.8], [0.1, 0.2]) == 1.0 and pw.auc([0.5], [0.5]) == 0.5 and pw.auc([0.1], [0.9]) == 0.0
    a, lo, hi = pw.auc_ci(list(np.linspace(0.4, 1, 30)), list(np.linspace(0, 0.6, 10)))
    assert lo <= a <= hi


def test_auc_and_h3_power_behave():
    assert pw.auc_power(168, 12, 0.95, sims=120, boots=80) > pw.auc_power(168, 12, 0.70, sims=120, boots=80)
    assert pw.h3_power(27) > 0.9 and pw.h3_power(27, true_vlm=0.45) < 0.1       # a VLM that truly binds <70% should rarely 'pass'


def test_kappa_power_is_a_coin_flip_at_the_bar_and_narrows_with_n():
    at_bar = pw.kappa_pass_prob(60, 0.60, sims=600)
    assert 0.3 < at_bar["p_pass"] < 0.7
    assert pw.kappa_pass_prob(60, 0.90, sims=600)["p_pass"] > 0.95
    assert pw.kappa_pass_prob(240, 0.6, sims=600)["halfwidth"] < at_bar["halfwidth"]


def test_power_table_flags_h2_underpowered_h5_descriptive_and_planning_override():
    rows = {r["id"]: r for r in pw.power_table({"n_hard": 42, "n_visual": 24, "n_chart": 27, "n_unans": 12, "n_ans": 168, "n_judge": 60})}
    assert not rows["H2"]["powered"] and rows["H5"]["descriptive"] and rows["H5"]["powered"] and "H5p" in rows
    assert rows["H1"]["power_at_planning"] > rows["H1"]["power_at_min"]
    big = {r["id"]: r for r in pw.power_table({"n_hard": 42, "n_visual": 24, "n_chart": 27, "n_unans": 12, "n_ans": 168, "n_judge": 60}, {"H2": 0.35})}
    assert big["H2"]["powered"]                                                     # the planning effect is an explicit, editable assumption


# ============================================================================== prereg: H5 descriptive, H5p, H3 populations
def _write(tmp_path, rel, obj):
    p = tmp_path / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj))


def test_h5_is_descriptive_and_h5p_is_three_state(tmp_path):
    def gate(pos_scores, neg_scores):
        probs = pos_scores + neg_scores
        _write(tmp_path, "dev_real/gate_curve.json", {"operating_point": {"unans_abstained": 8, "n_unanswerable": 12, "ans_abstained": 10, "n_answerable": 168},
                                                      "probs": probs, "answerable": [True] * len(pos_scores) + [False] * len(neg_scores)})
        return prereg.evaluate(tmp_path)
    rng = np.random.default_rng(0)
    V = gate(list(rng.uniform(0.6, 1, 168)), list(rng.uniform(0, 0.4, 12)))                      # perfect separation
    assert V["H5"]["status"] == "DESCRIPTIVE" and V["H5p"]["status"] == "PASS" and V["H5p"]["auc"] == 1.0
    V = gate(list(rng.uniform(0, 1, 168)), list(rng.uniform(0, 1, 12)))                          # no signal, 12 negatives
    assert V["H5p"]["status"] in ("INCONCLUSIVE", "FAIL") and V["H5p"]["status"] != "PASS"


def test_h3_reports_populations_and_flags_heterogeneity(tmp_path):
    ids = {f"a{i}": "lexical" for i in range(15)} | {f"b{i}": "visual_only" for i in range(15)}
    vlm = {q: (g == "lexical") or (int(q[1:]) < 2) for q, g in ids.items()}       # perfect on one population, ~13% on the other
    tess = {q: False for q in ids}
    _write(tmp_path, "vision/vision.json", {"backends": {"tesseract": {"binding_ok": {"mean": 0}, "latency_s": {"mean": 0.4}}, "vlm-structured": {"binding_ok": {"mean": .6}, "latency_s": {"mean": 9}}},
                                            "per_query": {"tesseract": tess, "vlm-structured": vlm}, "kinds": {q: "chart" for q in ids}, "groups": ids})
    h3 = prereg.evaluate(tmp_path)["H3"]
    assert h3["heterogeneous"] and set(h3["by_population"]) == {"lexical", "visual_only"} and "differed across chart populations" in h3["pop_note"]


def test_sealed_clause_block_contains_every_sentence_and_the_caveat():
    block = prereg.clause_block()
    for h, spec in prereg.HYPOTHESES.items():
        for status, sent in spec["sentences"].items():
            if sent:
                assert f"[{h}/{status}] {sent}" in block
    assert "[CAVEAT]" in block
    md = prereg.render_prereg({"split_hash": "x" * 64, "seed": 42, "counts": {"dev": 1, "test": 1}, "benchmark_files": {"b": "y" * 64}},
                              pw.power_table({"n_hard": 42, "n_visual": 24, "n_chart": 27, "n_unans": 12, "n_ans": 168, "n_judge": 60}), {"H2": "registered INCONCLUSIVE"})
    assert block in md and "registered INCONCLUSIVE" in md and "**NO**" in md


# ============================================================================== seal as a gate
def _sealed_repo(tmp_path, with_git=True):
    from documind.evaluation.prompt_seal import current_prompt_hashes
    from documind.evaluation.split import freeze_split, git_blob_hash, sha256_file

    d = tmp_path
    (d / "bench").mkdir()
    bf = d / "benchmark.jsonl"
    bf.write_text(json.dumps({"qid": "q1", "type": "factoid_text", "question": "?", "answerable": True, "evidence": [], "answer": None, "split": "dev", "group": "lexical", "meta": {}}) + "\n")
    sp = freeze_split([bf], d / "bench/split_v1.json")
    (d / "PHASE3_PREREG.md").write_text("# prereg\n" + prereg.clause_block() + "\n")
    seal = {"sealed_at": "t", "prereg_sha256": sha256_file(d / "PHASE3_PREREG.md"), "split_hash": sp["split_hash"], "split_git_blob": git_blob_hash(d / "bench/split_v1.json"),
            "benchmark_files": sp["benchmark_files"], "prompt_hashes": current_prompt_hashes()}
    (d / "bench/prereg.lock.json").write_text(json.dumps(seal))
    if with_git:
        run = lambda *a: subprocess.run(["git", "-c", "user.email=t@t", "-c", "user.name=t", *a], cwd=d, capture_output=True, check=True)
        run("init"); run("add", "bench", "PHASE3_PREREG.md"); run("commit", "-m", "seal")
    return d, bf


def _integrity(d, bf):
    return integrity(d / "PHASE3_PREREG.md", d / "bench/prereg.lock.json", d / "bench/split_v1.json", [bf], d / "bench/test_runs.jsonl")


@pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")
def test_seal_is_enforced_against_the_git_blob_not_just_the_internal_hash(tmp_path):
    d, bf = _sealed_repo(tmp_path)
    assert _integrity(d, bf)["valid"]
    doc = json.loads((d / "bench/split_v1.json").read_text())
    doc["counts"] = {"dev": 99, "test": 99}                       # a field NOT covered by split_hash: the logical hash would not notice
    (d / "bench/split_v1.json").write_text(json.dumps(doc, indent=1))
    r = _integrity(d, bf)
    assert not r["valid"] and any("sealed git blob" in p for p in r["problems"])
    subprocess.run(["git", "checkout", "--", "bench/split_v1.json"], cwd=d, check=True, capture_output=True)   # 'git checkout' restores the sealed version
    assert _integrity(d, bf)["valid"]


@pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")
def test_committed_split_that_differs_from_the_seal_is_detected(tmp_path):
    d, bf = _sealed_repo(tmp_path)
    doc = json.loads((d / "bench/split_v1.json").read_text())
    doc["counts"] = {"dev": 5, "test": 5}
    (d / "bench/split_v1.json").write_text(json.dumps(doc, indent=1))
    subprocess.run(["git", "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-am", "sneaky"], cwd=d, capture_output=True, check=True)
    r = _integrity(d, bf)
    assert any("COMMITTED split" in p for p in r["problems"])


def test_edited_sentence_in_code_or_prereg_is_detected(tmp_path):
    d, bf = _sealed_repo(tmp_path, with_git=False)
    assert _integrity(d, bf)["valid"]
    (d / "PHASE3_PREREG.md").write_text("# prereg\n(sentences removed)\n")
    r = _integrity(d, bf)
    assert any("modified after it was sealed" in p for p in r["problems"]) and any("differ from the sentences in the current code" in p for p in r["problems"])


def test_second_full_test_run_fails_the_check_seal_script(tmp_path):
    d, bf = _sealed_repo(tmp_path, with_git=False)
    (d / "data/synth").mkdir(parents=True)
    shutil.copy(bf, d / "data/synth/benchmark.jsonl")
    run = lambda: subprocess.run([sys.executable, str(ROOT / "scripts/check_seal.py")], cwd=d, capture_output=True, text=True)
    assert run().returncode == 0
    led = d / "bench/test_runs.jsonl"
    led.write_text("\n".join(json.dumps({"ts": "t", "command": "eval run", "out": "o", "n_queries": 5, "full": True, "git_commit": ""}) for _ in range(2)) + "\n")
    r = run()
    assert r.returncode == 1 and "2 full test runs" in r.stdout


def test_report_refuses_on_violation_unless_exploratory_and_pitch_is_always_generated(tmp_path):
    runs = tmp_path / "reports"
    runs.mkdir()
    args = dict(prereg=tmp_path / "P.md", seal=tmp_path / "none.json", split=tmp_path / "s.json", ledger=tmp_path / "l.jsonl", bench_files=[])
    with pytest.raises(ReportError, match="integrity violated"):
        build_portfolio(runs, **args, draft=True)
    md = build_portfolio(runs, **args, draft=True, exploratory=True)
    assert "EXPLORATORY" in md and "[DRAFT]" in md and "(H1: not yet run.)" in md
    pitch = md.split("## Pitch")[1]
    assert not any(ch.isdigit() for ch in pitch.replace("H1", "").replace("H2b", "").replace("H2", "").replace("H3", "").replace("H4", "").replace("H5p", "").replace("H5", "").replace("H6", "").replace("v2", "")), "a draft pitch must contain no numbers"
    with pytest.raises(ReportError, match="missing"):
        build_portfolio(runs, **args, exploratory=True)                              # not a draft: incomplete runs still cannot produce a final report


# ============================================================================== canary: each check against a deliberately broken fake
class _Clip(StubClipEmbedder):
    pass


def test_canary_text_dim_catches_declared_and_index_drift():
    assert cn.check_text_dim(HashEmbedder()).ok

    class Lying:                                   # declares 768 but its encoder produces 512 (config drift after a model swap)
        name, dim = "lying", 768
        def encode(self, texts, batch_size=64): return HashEmbedder().encode(texts)
    r = cn.check_text_dim(Lying())
    assert not r.ok and "declares dim=768 but produces 512" in r.message
    fake_index = type("I", (), {"text_vecs": np.zeros((3, 384)), "meta": {"text_embedder": "all-MiniLM-L6-v2"}})()
    r = cn.check_text_dim(HashEmbedder(), fake_index)
    assert not r.ok and "built with dim 384" in r.message and "rebuild the index" in r.message


def test_canary_clip_catches_bgr_flip_bad_norm_and_dim_mismatch(tmp_path):
    cn.make_canary_corpus(tmp_path)
    assert all(r.ok for r in cn.check_clip(StubClipEmbedder(), tmp_path))

    class Flipped(StubClipEmbedder):           # image tower sees red as blue and vice versa
        def encode_images(self, paths, batch_size=16):
            swap = {"red": "blue", "blue": "red", "green": "green"}
            return super().encode_images([str(Path(p).with_name("canary_" + swap[Path(p).stem.split("_")[1]] + ".png")) for p in paths])
    bad = [r for r in cn.check_clip(Flipped(), tmp_path) if not r.ok]
    assert bad and bad[0].name == "clip_color_binding" and "BGR" in bad[0].message

    class Unnormalised(StubClipEmbedder):
        def encode_text(self, texts, batch_size=32): return super().encode_text(texts) * 3.0
    r = cn.check_clip(Unnormalised(), tmp_path)[0]
    assert not r.ok and "not unit-norm" in r.message

    class OddDim(StubClipEmbedder):
        def encode_images(self, paths, batch_size=16): return super().encode_images(paths)[:, :100] * 1.0
    assert not cn.check_clip(OddDim(), tmp_path)[0].ok


def test_canary_fusion_catches_nan_and_division_by_zero():
    assert cn.check_fusion().ok
    r = cn.check_fusion(rrf_fn=lambda rk, k, w: [(1, float("nan"))] if rk.get("a") else [])
    assert not r.ok and "RRF" in r.message
    r = cn.check_fusion(minmax_fn=lambda sl, w: [(1, float("inf"))])
    assert not r.ok and "min-max" in r.message


class _Vlm:
    name = "fake"
    def __init__(self, outs): self.outs = list(outs); self.calls = 0
    def describe(self, p):
        self.calls += 1
        return self.outs.pop(0) if len(self.outs) > 1 else self.outs[0]


def test_canary_vlm_retries_then_fails_with_the_raw_output_shown(tmp_path):
    good = VisionResult(ocr_text="CANARY 42")
    junk = parse_vision_json("```json\n{\"caption\": \"trunc")          # truncated fenced JSON: unparseable
    assert junk.parsed is False
    assert cn.check_vlm_json(_Vlm([junk, junk, good]), tmp_path / "x.png").ok                    # recovers on attempt 3
    r = cn.check_vlm_json(_Vlm([junk]), tmp_path / "x.png")
    assert not r.ok and "did not parse in 3 attempts" in r.message and "trunc" in r.message
    r = cn.check_vlm_json(_Vlm([VisionResult(ocr_text="something else")]), tmp_path / "x.png")
    assert not r.ok and "'42'" in r.message


def test_canary_citation_and_judge_checks():
    assert cn.check_llm_citation(lambda: ("Every 7 hours [1].", 3)).ok
    r = cn.check_llm_citation(lambda: ("Every 7 hours.", 3))
    assert not r.ok and "citation format drift" in r.message
    assert "dangling" in cn.check_llm_citation(lambda: ("Every 7 hours [9].", 3)).message

    class J:
        def __init__(self, outs): self.outs = list(outs)
        def grade(self, *a, **k): return self.outs.pop(0)
    ok = {"answer": "correct", "citations": "supported"}
    assert cn.check_judge(J([ok, {"answer": "wrong", "citations": "none"}])).ok
    r = cn.check_judge(J([{"answer": "wrong", "citations": "none", "error": True}]))
    assert not r.ok and "not following the JSON rubric" in r.message
    soft = cn.check_judge(J([{"answer": "wrong", "citations": "none"}, {"answer": "wrong", "citations": "none"}]))
    assert soft.ok and "sanity" in soft.message                       # valid labels but a rubric that grades a right answer wrong is surfaced


def test_canary_timing_flags_a_cold_vlm():
    assert cn.check_timing({"vlm_per_image_s": 3.0}).ok
    r = cn.check_timing({"vlm_per_image_s": 95.0})
    assert not r.ok and "ollama ps" in r.message


def test_canary_runs_end_to_end_with_fakes_and_touches_nothing_outside_its_directory(tmp_path):
    work = tmp_path / "w"
    work.mkdir()
    before = set(work.parent.rglob("*"))

    def factory(corpus):
        return lambda q, permissive=False: ("Every 7 hours [1]." if "restart" in q else "I could not find that.", 3, "refund" in q and not permissive)
    rep = cn.run_canary(HashEmbedder(), StubClipEmbedder(), _Vlm([VisionResult(ocr_text="CANARY 42")]), factory, None, work / "canary")
    assert rep["passed"] and rep["touched"]["bench"] is False
    created = {p for p in work.parent.rglob("*")} - before
    assert all("canary" in str(p) for p in created) and not (work / "bench").exists() and not (tmp_path / "bench").exists()


# ============================================================================== router audit, QTO-CV, overlap regression
def _q(i, type_, question, image=False):
    return Query(f"q{i}", type_, question, True, [{"doc": "d", "kind": "image" if image else "text", "image": "i.png", "quotes": ["alpha beta gamma delta"]}], {"kind": "groups", "groups": [["x"]]})


def test_classifier_audit_precision_recall_and_per_type():
    qs = [_q(0, "visual_chart", "revenue by region?", True), _q(1, "visual_screenshot", "in the screenshot what is x", True), _q(2, "factoid_text", "what is the chart limit"), _q(3, "factoid_text", "what is the limit")]
    a = classifier_audit(qs, ["screenshot", "chart"])
    assert (a["tp"], a["fp"], a["fn"], a["tn"]) == (1, 1, 1, 1) and a["by_type"]["visual_chart"]["recall"] == 0.0 and a["by_type"]["visual_screenshot"]["recall"] == 1.0


def test_lexicon_ablation_ranges_and_random_null():
    qs = [_q(i, "visual_screenshot", f"in the screenshot number {i}", True) for i in range(10)] + [_q(10 + i, "factoid_text", f"what is limit {i}") for i in range(10)]
    r = lexicon_ablation(qs, ["screenshot", "chart"], ["limit", "number", "what", "alpha", "beta"], None, n_random=40)
    assert r["baseline"]["f1"] == 1.0 and r["A_leave_one_out"]["per_word"]["screenshot"]["f1"] == 0.0     # the single load-bearing word is found
    assert r["range"]["f1_min"] == 0.0 and r["range"]["f1_max"] == 1.0 and "f1_p95" in r["B_random_replacement"]


def test_expansion_sees_only_keywords_and_filters_garbage():
    class C:
        def __init__(self): self.prompts = []
        def chat(self, model, messages, **k): self.prompts.append(messages[0]["content"]); return 'Sure: ["picture", "Dashboard", "x", "two words", "photo", "chart"]'
    c = C()
    out = expand_lexicon(c, "m", ["chart", "screenshot"])
    assert out == ["dashboard", "photo", "picture"] and "revenue" not in c.prompts[0]


def test_qto_cv_never_trains_on_the_held_out_type(monkeypatch):
    from documind.evaluation import tuning

    def pool(i, t):
        lists = {"bm25": [(0, 1.0), (1, 0.5)], "dense": [(1, 1.0), (0, 0.5)]}
        return tuning.Pool(f"q{i}", "g", lists, {0}, [{0}], False, t)
    pools = [pool(i, "ab"[i % 2]) for i in range(20)]
    seen = []
    real = tuning._argmax
    monkeypatch.setattr(tuning, "_argmax", lambda train, grid, k: (seen.append({p.type for p in train}), real(train, grid, k))[1])
    out = tuning.qto_cv(pools, ["bm25", "dense"])
    assert out["n"] == 20 and set(out["types"]) == {"a", "b"}
    assert all(len(s) == 1 for s in seen) and {"a"} in seen and {"b"} in seen         # each search saw ONLY the other type


def test_overlap_regression_recovers_a_known_dependence_and_finds_no_phantom_fusion_effect():
    rng = np.random.default_rng(3)
    qs, pq = [], {c: {} for c in ("bm25", "dense", "fused")}
    for i in range(160):
        k = int(rng.integers(0, 5))                               # number of evidence words the query repeats
        evidence = " ".join(f"w{j}" for j in range(5))
        question = " ".join(f"w{j}" for j in range(k)) + " zzz"
        qs.append(Query(f"q{i}", "factoid_text" if i % 2 else "table_lookup", question, True, [{"doc": "d", "kind": "text", "quotes": [evidence]}], {"kind": "groups", "groups": [["x"]]}))
        hit = bool(rng.random() < (0.1 + 0.2 * k))                # BM25 hit probability rises with overlap; fused is IDENTICAL (no extra effect)
        for c in pq:
            pq[c][f"q{i}"] = {"hit": hit}
    R = regress(qs, pq)
    assert R["coefficients"]["overlap"]["coef"] > 0.5 and R["coefficients"]["overlap"]["p"] < 0.01
    assert abs(R["coefficients"]["channel_fused"]["coef"]) < 0.3 and "not significant" in interpret(R)


# ============================================================================== paired delta vs stand-in
def _analysis(d, hits):
    d.mkdir(parents=True)
    pq = {f"q{i}": {"type": "t1" if i < 20 else "t2", "answerable": True, "abstained": False, "hit": h, "complete": h} for i, h in enumerate(hits)}
    (d / "analysis.json").write_text(json.dumps({"overall": {}, "by_type": {}, "per_query": pq}))
    (d / "run_meta.json").write_text("{}")


def test_paired_delta_flags_a_standin_that_overestimates(tmp_path):
    _analysis(tmp_path / "a", [True] * 40)
    _analysis(tmp_path / "b", [True] * 20 + [False] * 8 + [True] * 12)            # 'real' loses 8 of 40: -20 pts overall, -40 in t2
    md = build_paired_delta(tmp_path / "a", tmp_path / "b")
    assert "OVERESTIMATED" in md and "**FLAG**" in md and "-20.0" in md
    _analysis(tmp_path / "c", [True] * 38 + [False] * 2)
    assert "OVERESTIMATED" not in build_paired_delta(tmp_path / "a", tmp_path / "c")     # -5 pts is not flagged
    _analysis(tmp_path / "d", [True] * 20 + [False] * 5 + [True] * 15)                   # overall -12.5, but one small type at -25
    md = build_paired_delta(tmp_path / "a", tmp_path / "d")
    assert "OVERESTIMATED" not in md and "noisy" in md and "**FLAG**" not in md          # a per-type dip is informational, never a verdict
    old = tmp_path / "old"
    old.mkdir()
    (old / "analysis.json").write_text(json.dumps({"overall": {}}))
    with pytest.raises(FileNotFoundError, match="per_query"):
        build_paired_delta(old, tmp_path / "b")


# ============================================================================== judge workflow
def test_judge_kappa_refuses_ungraded_rows_and_lists_worst_disagreements_with_queries():
    from documind.evaluation.judge import calibrate, calibration_markdown

    sheet = [{"qid": f"q{i}", "question": f"Question {i}?", "answer": f"ans {i}", "human_answer": h, "human_citations": "supported"}
             for i, h in enumerate(["correct", "wrong", "partial", "correct", "wrong", "correct"])]
    J = {f"q{i}": {"answer": a, "citations": "supported", "reason": f"because {i}"} for i, a in enumerate(["correct", "correct", "partial", "wrong", "wrong", "correct"])}
    R = {k: dict(v) for k, v in J.items()}
    C = calibrate(sheet, J, R)
    assert [w["qid"] for w in C["judge_worst"]][:2] == ["q3", "q1"] and C["judge_worst"][0]["distance"] == 2        # correct-vs-wrong ranks above wrong-vs-correct? both 2; q3 first by qid ordering
    md = calibration_markdown(C, "m")
    assert "Question 3?" in md and "judge reason" in md
    sheet[2]["human_answer"] = ""
    with pytest.raises(ValueError, match="not graded"):
        calibrate(sheet, J, R)


def test_vision_fallback_is_marked_unparsed():
    assert parse_vision_json('{"caption": "c", "visible_text": "t"}').parsed is True
    assert parse_vision_json("just some prose").parsed is False
