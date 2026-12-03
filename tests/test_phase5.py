import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from documind.evaluation import power as pw, prereg, tuning
from documind.evaluation.ablations import chunking_answer_ablation, gate_utility
from documind.evaluation.baselines import composition_diff, fingerprint, make_baseline
from documind.evaluation.benchmark import EvidenceResolver, Query, save_benchmark
from documind.evaluation.citation_structure import item_relation, pointer_class, structural_ceiling
from documind.evaluation.real_gate import check_real_gate
from documind.evaluation.report_build import build_portfolio
from documind.evaluation.router_audit import (caption_lexicon, classifier_audit, compare_lexicons, keyword_confusion, router_floor, router_scope)
from documind.embedding import HashEmbedder
from documind.index import HybridIndex
from documind.ingest.chunking import chunk_document
from documind.ingest.parsers import parse_markdown
from documind.pipeline import DocuMind
from documind.retrieval.retriever import Retriever
from documind.schema import Block, ParsedDoc

ROOT = Path(__file__).resolve().parents[1]


def _q(i, type_, group, question, image=False):
    ev = [{"doc": "d.md", "kind": "image", "image": "i.png", "needs": []}] if image else [{"doc": "d.md", "kind": "text", "quotes": ["alpha beta"]}]
    return Query(f"q{i}", type_, question, True, ev, {"kind": "groups", "groups": [["x"]]}, group=group)


def _router_queries():
    return ([_q(i, "ph_visual", "visual_only", f"what is stamped on form {i}", True) for i in range(6)]
            + [_q(10 + i, "visual_chart", "lexical", f"which region had the highest revenue in Q{i}", True) for i in range(6)]
            + [_q(20 + i, "factoid_text", "lexical", f"how often is billing {i} backed up") for i in range(6)])


# ============================================================================ 5.1 router diagnosis
def test_audit_by_group_and_recall_floor_decisions():
    a = classifier_audit(_router_queries(), ["stamped", "chart"])
    assert a["by_group"]["visual_only"]["recall"] == 1.0 and a["by_group"]["lexical"]["recall"] == 0.0
    assert router_floor(a)["ok"] and router_floor(a)["recall"] == 1.0                       # H2b's population is covered
    bad = classifier_audit(_router_queries(), ["chart"])                                     # a lexicon that never fires there
    f = router_floor(bad)
    assert not f["ok"] and f["recall"] == 0.0 and "floor" in f["reason"]
    tiny = classifier_audit(_router_queries()[:3], ["stamped"])
    assert not router_floor(tiny)["ok"] and "fewer than" in router_floor(tiny)["reason"]     # too few queries cannot decide the floor
    sc = router_scope(a)
    assert sc["visual_only"]["in_scope"] and not sc["lexical"]["in_scope"]                   # the router claims nothing where it never fires


def test_keyword_confusion_diagnoses_zero_recall_as_no_lexicon_word_present():
    qs = _router_queries() + [_q(40, "factoid_text", "lexical", "how long is the screen refresh")]
    kc = keyword_confusion(qs, ["stamped", "chart", "screen", "diagram"])
    assert "chart" in kc["never_fire"] and "diagram" in kc["never_fire"] and kc["false_positive_words"] == ["screen"]
    d = kc["image_types"]
    assert d["visual_chart"]["routed"] == 0 and "no lexicon word occurs" in d["visual_chart"]["diagnosis"]
    assert d["ph_visual"]["recall"] == 1.0 and d["ph_visual"]["diagnosis"] == "fires on all of them"


def test_plans_chart_vocabulary_cannot_repair_recall_because_the_queries_never_say_chart():
    qs = _router_queries()
    cmp_ = compare_lexicons(qs, {"orig": ["stamped"], "plan": ["stamped", "axis", "plot", "spine", "legend", "series", "scale", "chart", "bar"]})
    assert cmp_["orig"]["recall_by_type"]["visual_chart"] == cmp_["plan"]["recall_by_type"]["visual_chart"] == 0.0


def test_caption_lexicon_takes_only_tokens_unique_to_image_alt_text():
    mk = lambda i, alt, text: ParsedDoc(f"d{i}", f"d{i}", [Block("paragraph", text), Block("image", "", image_path=f"/x/{i}.png", meta={"alt": alt})]).finalize()
    docs = [mk(0, "Scanned approval form 1", "The revenue grew."), mk(1, "Scanned approval form 2", "Revenue by region."), mk(2, "Revenue by region chart", "Plain text only.")]
    lex = caption_lexicon(docs)
    assert "scanned" in lex and "approval" in lex and "revenue" not in lex and "region" not in lex      # 'revenue'/'region' also occur in text: not a visual signal


def _res(router_hits, global_hits):
    n = len(router_hits)
    mk = lambda h: {"nested": {"hits": {f"q{i}": bool(v) for i, v in enumerate(h)}, "tuned_hit": {"mean": sum(h) / n}}}
    return {"router": mk(router_hits), "global": mk(global_hits)}


def test_router_adoption_never_on_a_tie_or_a_one_query_edge():
    ok_floor = {"ok": True, "recall": 1.0}
    tie = _res([1] * 60 + [0] * 40, [1] * 60 + [0] * 40)
    tie["router_vs_global"] = tuning.router_vs_global(tie)
    a = tuning.router_adoption(tie, "PASS", ok_floor)
    assert not a["adopted"] and any("margin" in r for r in a["reasons"])
    edge = _res([1] * 61 + [0] * 39, [1] * 60 + [0] * 40)                                # +1 pt, one query: the OLD rule (strict >) would have adopted
    edge["router_vs_global"] = tuning.router_vs_global(edge)
    assert edge["router"]["nested"]["tuned_hit"]["mean"] > edge["global"]["nested"]["tuned_hit"]["mean"]
    assert not tuning.router_adoption(edge, "PASS", ok_floor)["adopted"]
    big = _res([1] * 85 + [0] * 15, [1] * 60 + [0] * 40)                                  # +25 pts, all discordant in router's favour
    big["router_vs_global"] = tuning.router_vs_global(big)
    assert tuning.router_adoption(big, "PASS", ok_floor)["adopted"]
    r = tuning.router_adoption(big, "INCONCLUSIVE", {"ok": False, "reason": "router recall 0.00 < floor 0.50 on 'visual_only'"})
    assert not r["adopted"] and len(r["reasons"]) == 2 and not r["conditions"]["H2b_passed"] and not r["conditions"]["recall_floor_met_on_visual_only"]


def test_h2b_is_untestable_when_the_recall_floor_fails_and_testable_otherwise(tmp_path):
    def run(recall):
        for d in ("fusion_pixel_dev",):
            (tmp_path / d).mkdir(exist_ok=True)
        pq = lambda f: {f"v{i}": {"hit": f(i), "complete": f(i)} for i in range(30)}
        (tmp_path / "fusion_pixel_dev/fusion_matrix.json").write_text(json.dumps({"k": 5, "channels": ["clip", "fused"], "per_query": {"clip": pq(lambda i: i < 27), "fused": pq(lambda i: i < 3)}, "qgroup": {f"v{i}": "visual_only" for i in range(30)}}))
        (tmp_path / "router_classifier_audit.json").write_text(json.dumps({"by_group": {"visual_only": {"recall": recall, "image_queries": 24}, "lexical": {"recall": 0.0, "image_queries": 15}}}))
        return prereg.evaluate(tmp_path)["H2b"]
    v = run(1.0)
    assert v["status"] == "PASS" and "visual_only 1.00" in v["scope_note"] and "lexical 0.00" in v["scope_note"]
    assert "scoped" in prereg.sentence_for("H2b", v) or "router recall by group" in prereg.sentence_for("H2b", v)
    u = run(0.2)
    assert u["status"] == "UNTESTABLE" and "could not be tested" in prereg.sentence_for("H2b", u)


# ============================================================================ 5.5 H6 / H5' language and the plan's backwards power linkage
def test_h6_three_state_by_confidence_interval(tmp_path):
    def run(k, lo, hi):
        (tmp_path / "kappa.json").write_text(json.dumps({"n": 60, "judge_answer_kappa_quadratic": {"kappa": k, "ci": [lo, hi]}}))
        return prereg.evaluate(tmp_path)["H6"]["status"]
    assert run(0.80, 0.65, 0.92) == "PASS" and run(0.40, 0.25, 0.55) == "FAIL"
    assert run(0.66, 0.50, 0.80) == "INCONCLUSIVE"                      # point above 0.60 but the interval overlaps it: NOT a pass (the plan's PASS/FAIL-by-point left INCONCLUSIVE empty)
    assert run(0.55, 0.40, 0.70) == "INCONCLUSIVE"


def test_kappa_ci_rule_power_and_outcome_probabilities_sum_to_one():
    lo, mid, hi = (pw.kappa_ci_pass_prob(60, t, sims=150, boots=80) for t in (0.60, 0.75, 0.95))
    assert lo["p_pass"] < 0.15 < 0.8 < hi["p_pass"] and abs(mid["p_pass"] + mid["p_fail"] + mid["p_inconclusive"] - 1) < 1e-9
    assert mid["p_inconclusive"] > 0.2                                   # an adequate (not excellent) judge is mostly INCONCLUSIVE at n=60


def test_raising_the_auc_bar_to_the_expected_auc_lowers_power_not_raises_it():
    g = pw.auc_bar_grid(168, 12, bars=(0.80, 0.90), true_aucs=(0.90,), sims=60, boots=50)
    assert g["bar 0.90"]["true 0.90"] < g["bar 0.80"]["true 0.90"]       # the plan proposed 0.90 to 'make the test decisive'; it halves power there


# ============================================================================ 5.2 structural citation check
def _doc(tmp_path):
    (tmp_path / "a.md").write_text("# A\n\nThe alpha limit is 5 days per week. " + "Filler sentence about nothing. " * 30 + "\n\n# B\n\nBeta rate is 70 dollars.\n", encoding="utf-8")
    (tmp_path / "b.md").write_text("# C\n\nGamma holds 9 units.\n", encoding="utf-8")
    return [parse_markdown(tmp_path / "a.md", tmp_path), parse_markdown(tmp_path / "b.md", tmp_path)]


def test_item_relation_covers_partial_offset_and_wrong_document(tmp_path):
    docs = _doc(tmp_path)
    ix = HybridIndex.build([c for d in docs for c in chunk_document(d, "fixed", {}, None, size=60, overlap=0)], {d.doc_id: d.text for d in docs}, HashEmbedder())
    res = EvidenceResolver(ix.docs)
    long_quote = "The alpha limit is 5 days per week. Filler sentence about nothing."          # longer than a 60-char chunk: no chunk can contain it
    item = {"doc": "a.md", "kind": "text", "quotes": ["The alpha limit is 5"]}
    chunks = ix.chunks
    covering = next(c for c in chunks if c.doc_id == "a.md" and c.covers(res.spans(item)[0]))
    assert item_relation(covering, item, res) == "covers"
    frag = {"doc": "a.md", "kind": "text", "quotes": [long_quote]}
    partial = next(c for c in chunks if c.doc_id == "a.md" and any(s < res.spans(frag)[0][1] and e > res.spans(frag)[0][0] for s, e in c.spans))
    assert item_relation(partial, frag, res) == "partial_overlap"
    far = next(c for c in chunks if c.doc_id == "a.md" and "Beta" in c.text)
    assert item_relation(far, item, res) == "right_doc_wrong_offset"
    other = next(c for c in chunks if c.doc_id == "b.md")
    assert item_relation(other, item, res) == "wrong_document"
    assert pointer_class(other, [item, {"doc": "b.md", "kind": "text", "quotes": ["Gamma holds 9"]}], res) == "covers"      # best over a multi-evidence query


def test_structural_ceiling_oracle_vs_adversary(tmp_path):
    docs = _doc(tmp_path)
    chunks = [c for d in docs for c in chunk_document(d, "layout", {}, None, size=300)]
    ix = HybridIndex.build(chunks, {d.doc_id: d.text for d in docs}, HashEmbedder())
    qs = [Query("q1", "factoid_text", "alpha?", True, [{"doc": "a.md", "kind": "text", "quotes": ["The alpha limit is 5 days per week."]}], {"kind": "groups", "groups": [["5"]]}),
          Query("q2", "factoid_text", "gamma?", True, [{"doc": "b.md", "kind": "text", "quotes": ["Gamma holds 9 units."]}], {"kind": "groups", "groups": [["9"]]}),
          Query("q3", "unanswerable", "nothing?", False)]
    oracle = structural_ceiling(ix, qs, lambda q: sorted(ix.chunks, key=lambda c: -(("alpha" in q and "alpha" in c.text.lower()) + ("gamma" in q and "gamma" in c.text.lower()))), 5)
    assert oracle["n"] == 2 and oracle["top1_covers"] == 1.0 and oracle["topk_complete"] == 1.0
    adversary = structural_ceiling(ix, qs, lambda q: [c for c in ix.chunks if (c.doc_id == "b.md") == ("alpha" in q)], 5)
    assert adversary["top1"]["wrong_document"] == 1.0 and adversary["top1_covers"] == 0.0


def test_chunking_answer_ablation_runs_and_pairs_every_strategy(tmp_path):
    docs = _doc(tmp_path)
    qs = [Query("q1", "factoid_text", "What is the alpha limit?", True, [{"doc": "a.md", "kind": "text", "quotes": ["The alpha limit is 5 days per week."]}], {"kind": "groups", "groups": [["5"]]}, split="dev"),
          Query("q2", "factoid_text", "What is the beta rate?", True, [{"doc": "a.md", "kind": "text", "quotes": ["Beta rate is 70 dollars."]}], {"kind": "groups", "groups": [["70"]]}, split="dev"),
          Query("q3", "factoid_text", "How many units does gamma hold?", True, [{"doc": "b.md", "kind": "text", "quotes": ["Gamma holds 9 units."]}], {"kind": "groups", "groups": [["9"]]}, split="dev")]
    from documind.guardrail import EvidenceGate

    factory = lambda ix, r: DocuMind(ix, r, gate=EvidenceGate.permissive(), use_extractive=True)
    out = chunking_answer_ablation(docs, {}, qs, HashEmbedder(), None, factory, ("fixed", "semantic", "layout"), 5, None, lambda *_: None)
    assert set(out["strategies"]) == {"fixed", "semantic", "layout"} and len(out["paired"]) == 6 and all("p_holm" in r for r in out["paired"])
    assert set(out["per_query"]["layout"]) == {"q1", "q2", "q3"} and out["strategies"]["layout"]["answer_accuracy"]["n"] == 3


# ============================================================================ 5.3 gate utility
def test_gate_utility_thresholds_rise_with_ratio_and_stable_interval_contains_reference():
    rng = np.random.default_rng(0)
    probs = list(rng.uniform(0.5, 1, 150)) + list(rng.uniform(0.0, 0.7, 12))
    ans = [True] * 150 + [False] * 12
    u = gate_utility(probs, ans)
    thr = [t["threshold"] for t in u["table"]]
    assert thr == sorted(thr) and u["table"][0]["ratio"] == 1
    lo, hi = u["stable_interval"]
    assert lo <= u["reference_ratio"] <= hi and u["break_even_ratios"] == sorted(u["break_even_ratios"])
    assert u["n_unanswerable"] == 12 and u["n_answerable"] == 150


# ============================================================================ 5.4 baselines bound to composition
def test_fingerprint_and_composition_diff(tmp_path):
    a = [Query("q1", "factoid_text", "?", True), Query("q2", "exact_id", "?", True)]
    b = a + [Query("q3", "factoid_text", "?", True)]
    save_benchmark(a, tmp_path / "a.jsonl"); save_benchmark(b, tmp_path / "b.jsonl")
    fa, fb = fingerprint(tmp_path / "a.jsonl"), fingerprint(tmp_path / "b.jsonl")
    assert composition_diff(fa, fa) == [] and "factoid_text: 1 -> 2" in composition_diff(fa, fb) and "n 2 -> 3" in composition_diff(fa, fb)


def test_regression_check_refuses_missing_fingerprint_and_mismatched_composition(tmp_path):
    save_benchmark([Query("q1", "factoid_text", "?", True)], tmp_path / "bench.jsonl")
    save_benchmark([Query("q1", "factoid_text", "?", True), Query("q2", "factoid_text", "?", True)], tmp_path / "other.jsonl")
    ci = lambda m: {"mean": m}
    body = {"overall": {"hit": ci(0.9), "complete": ci(0.9), "doc_hit": ci(0.9)}, "by_type": {}}
    (tmp_path / "cur.json").write_text(json.dumps(body))
    run = lambda base, bench: subprocess.run([sys.executable, str(ROOT / "scripts/check_regression.py"), str(tmp_path / base), str(tmp_path / "cur.json"), "--benchmark", str(tmp_path / bench)], capture_output=True, text=True)
    (tmp_path / "old.json").write_text(json.dumps(body))
    r = run("old.json", "bench.jsonl")
    assert r.returncode == 2 and "no composition fingerprint" in r.stdout
    (tmp_path / "fp.json").write_text(json.dumps({**body, "fingerprint": fingerprint(tmp_path / "bench.jsonl")}))
    assert run("fp.json", "bench.jsonl").returncode == 0
    r = run("fp.json", "other.jsonl")
    assert r.returncode == 2 and "DIFFERENT benchmark composition" in r.stdout


def test_committed_baselines_are_reproducible_and_fingerprinted(tmp_path):
    from documind.evaluation.synth import generate
    from documind.evaluation.synth_hard import generate_hard

    generate(tmp_path, seed=7); generate_hard(tmp_path, seed=7)
    for name, f in (("main", "benchmark.jsonl"), ("hard", "paraphrase_hard.jsonl")):
        committed = json.loads((ROOT / f"baselines/offline_{name}.json").read_text())
        fresh = make_baseline(tmp_path / "corpus", tmp_path / f)
        assert committed["fingerprint"]["sha256"] == fresh["fingerprint"]["sha256"]                  # the baseline was measured on exactly this composition
        assert committed["overall"]["hit"]["mean"] == pytest.approx(fresh["overall"]["hit"]["mean"])   # ...and regenerating it reproduces the stored number


# ============================================================================ 5.6 real-model gate
def _gate_kwargs(tmp_path, with_seal=True):
    from test_phase4 import _sealed_repo

    d, bf = _sealed_repo(tmp_path, with_git=False)
    return d, bf, dict(canary=d / "canary/canary_report.json", lock=d / "models.lock.json", reports=d / "reports", prereg=d / "PHASE3_PREREG.md",
                       seal=d / "bench/prereg.lock.json", split=d / "bench/split_v1.json", ledger=d / "bench/test_runs.jsonl", bench_files=[bf])


def _canary_ok(d, **over):
    (d / "canary").mkdir(exist_ok=True)
    rep = {"passed": True, "models": {"stub": False}, "checks": [{"name": "report_build_smoke", "ok": True}]}
    rep.update(over)
    (d / "canary/canary_report.json").write_text(json.dumps(rep))


def _reseal_with_facts(d, **over):
    """what `bench seal` records at the moment of sealing, via the same function the CLI uses"""
    from documind.evaluation.real_gate import seal_facts

    sp = d / "bench/prereg.lock.json"
    s = json.loads(sp.read_text())
    s.update(seal_facts(d / "canary/canary_report.json", d / "models.lock.json", d / "reports"))
    s.update(over)
    sp.write_text(json.dumps(s))


def test_real_gate_lists_every_missing_precondition_then_opens(tmp_path):
    d, bf, kw = _gate_kwargs(tmp_path)
    closed = check_real_gate(**kw)
    text = " | ".join(closed)
    assert "no canary report" in text and "models are not locked" in text and "no real-model dev run" in text
    _canary_ok(d, models={"stub": True})
    assert any("stand-in components" in p for p in check_real_gate(**kw))
    _canary_ok(d, passed=False)
    assert any("FAILED" in p for p in check_real_gate(**kw))
    _canary_ok(d, checks=[])
    assert any("report_build_smoke" in p for p in check_real_gate(**kw))           # a canary that never pushed its traces through the report builder is not enough
    _canary_ok(d)
    (d / "models.lock.json").write_text(json.dumps({"sentence-transformers/all-MiniLM-L6-v2": "abc"}))
    (d / "reports/dev_real").mkdir(parents=True)
    (d / "reports/dev_real/run_meta.json").write_text(json.dumps({"split": "dev", "stub_models": False, "llm": "qwen2.5:7b"}))
    # every precondition exists NOW, but the seal in this repo was written before any of them: the ORDER is enforced
    late = " | ".join(check_real_gate(**kw))
    assert "written BEFORE `lock-models`" in late and "before a passing REAL canary" in late and "before any real-model dev run" in late
    _reseal_with_facts(d)
    assert check_real_gate(**kw) == []                                              # canary -> lock -> dev -> seal, in that order: the gate opens
    (d / "models.lock.json").write_text(json.dumps({"sentence-transformers/all-MiniLM-L6-v2": "DIFFERENT"}))
    assert any("models.lock.json changed after the seal" in p for p in check_real_gate(**kw))
    (d / "models.lock.json").write_text(json.dumps({"sentence-transformers/all-MiniLM-L6-v2": "abc"}))
    assert check_real_gate(**kw) == []
    (d / "bench/test_runs.jsonl").write_text(json.dumps({"ts": "t", "command": "eval run", "out": "o", "n_queries": 1, "full": True, "git_commit": ""}) + "\n")
    assert any("test pass is spent" in p for p in check_real_gate(**kw))             # ...and closes again once the test set is touched
    assert not any("test pass is spent" in p for p in check_real_gate(**kw, allow_spent=True))   # --exploratory: the other preconditions still apply, this one is waived
    (d / "bench/test_runs.jsonl").unlink()
    (d / "reports/dev_real/run_meta.json").write_text(json.dumps({"split": "dev", "stub_models": False, "llm": "retrieval-only"}))
    assert any("no real-model dev run" in p for p in check_real_gate(**kw))          # a retrieval-only dev run is not a live-LLM run


def test_canary_report_records_whether_components_were_stand_ins(tmp_path):
    from documind import canary as cn
    from documind.embedding import StubClipEmbedder

    rep = cn.run_canary(HashEmbedder(), StubClipEmbedder(), None, None, None, tmp_path / "c", models={"text": "hash", "stub": True})
    assert rep["models"]["stub"] is True
    assert json.loads((tmp_path / "c/canary_report.json").read_text())["models"]["stub"] is True


# ============================================================================ plan premises pinned as facts
def test_pitch_never_quotes_a_per_type_delta_row(tmp_path):
    runs = tmp_path / "reports"
    runs.mkdir()
    (runs / "delta_vs_stand-in.md").write_text("| hit / factoid_text | 9 | 80% -> 40% | -40.0 | SENTINEL-DELTA-ROW |\n")
    (runs / "delta.md").write_text("SENTINEL-DELTA-ROW")
    md = build_portfolio(runs, tmp_path / "P.md", tmp_path / "none.json", tmp_path / "s.json", tmp_path / "l.jsonl", [], draft=True, exploratory=True)
    assert "SENTINEL-DELTA-ROW" not in md and "factoid_text" not in md


def test_h5_power_note_shows_the_bar_grid():
    rows = {r["id"]: r for r in pw.power_table({"n_hard": 42, "n_visual": 24, "n_chart": 27, "n_unans": 12, "n_ans": 168, "n_judge": 60})}
    assert "bar 0.80" in rows["H5p"]["note"] and "bar 0.90" in rows["H5p"]["note"] and "INCONCLUSIVE" in rows["H6"]["note"]
