import json
import math
import random
from pathlib import Path

import pytest

from documind.evaluation import prereg, tuning
from documind.evaluation.ablations import gate_curve
from documind.evaluation.benchmark import Query, save_benchmark
from documind.evaluation.power import mde, paired_power
from documind.evaluation.report_build import ReportError, render_template
from documind.evaluation.split import SplitError, final_test_runs, freeze_split, load_split, load_with_split
from documind.retrieval.retriever import RetrieverConfig, is_visual_query


# ------------------------------------------------------------------------------------ split
def _bench(tmp_path, n=60):
    qs = [Query(f"q{i:03d}", ("a", "b", "c")[i % 3] if False else ["factoid_text", "table_lookup", "unanswerable"][i % 3], "Q?", i % 3 != 2) for i in range(n)]
    hard = [Query(f"h{i:03d}", "ph_text", "Q?", True, meta={"anchors": ["x"] if i % 2 else []}, group="paraphrase_hard") for i in range(20)]
    save_benchmark(qs, tmp_path / "benchmark.jsonl"); save_benchmark(hard, tmp_path / "paraphrase_hard.jsonl")
    return [tmp_path / "benchmark.jsonl", tmp_path / "paraphrase_hard.jsonl"]


def test_split_is_deterministic_stratified_and_complete(tmp_path):
    files = _bench(tmp_path)
    a = freeze_split(files, tmp_path / "a.json", seed=42)
    b = freeze_split(files, tmp_path / "b.json", seed=42)
    c = freeze_split(files, tmp_path / "c.json", seed=43)
    assert a["split_hash"] == b["split_hash"] != c["split_hash"]
    assert len(a["assignment"]) == 80 and set(a["assignment"].values()) == {"dev", "test"}
    for t, cnt in a["counts_by_type"].items():
        assert cnt["dev"] >= 1 and cnt["test"] >= 1, t               # no stratum is empty on either side
    assert abs(a["counts"]["dev"] / 80 - 0.6) < 0.06


def test_split_detects_tampering_and_benchmark_drift(tmp_path):
    files = _bench(tmp_path)
    freeze_split(files, tmp_path / "s.json")
    assert {q.split for q in load_with_split(files, tmp_path / "s.json")} == {"dev", "test"}
    doc = json.loads((tmp_path / "s.json").read_text())
    doc["assignment"]["q000"] = "test" if doc["assignment"]["q000"] == "dev" else "dev"
    (tmp_path / "t.json").write_text(json.dumps(doc))
    with pytest.raises(SplitError, match="edited after it was frozen"):
        load_split(tmp_path / "t.json")
    files[0].write_text(files[0].read_text() + "\n")
    with pytest.raises(SplitError, match="changed since the split was frozen"):
        load_with_split(files, tmp_path / "s.json")


def test_ledger_counts_only_full_eval_runs():
    led = [{"command": "eval run", "full": False}, {"command": "eval ablate", "full": True}, {"command": "eval run", "full": True}]
    assert len(final_test_runs(led)) == 1


# ---------------------------------------------------------------------------------- verdicts
def _v(a_wins, b_wins, both, neither, min_effect):
    a = [1] * (a_wins + both) + [0] * (b_wins + neither)
    b = [0] * a_wins + [1] * b_wins + [1] * both + [0] * neither
    # a_wins: only-a; b_wins: only-b
    a = [1] * a_wins + [0] * b_wins + [1] * both + [0] * neither
    b = [0] * a_wins + [1] * b_wins + [1] * both + [0] * neither
    return prereg.paired_verdict(a, b, min_effect)


def test_three_state_verdicts():
    big = _v(14, 1, 10, 15, 0.05)                      # large effect, n=40
    assert prereg.status_from_paired(big, min(1, 4 * big["p"])) == "PASS"
    small = _v(5, 3, 12, 20, 0.05)                     # +5 pts at n=40: cannot be distinguished
    assert prereg.status_from_paired(small, min(1, 4 * small["p"])) == "INCONCLUSIVE"
    null = _v(10, 10, 150, 130, 0.05)                  # n=300, truly no difference: effect RULED OUT
    assert null["hi"] < 5 and prereg.status_from_paired(null, 1.0) == "FAIL"


def test_significant_but_below_minimum_effect_is_not_a_pass():
    v = _v(60, 30, 400, 510, 0.10)                     # +3 pts, highly significant, but below the +10 minimum
    assert v["p"] < 0.01 and prereg.status_from_paired(v, min(1, 4 * v["p"])) != "PASS"


def _fm(groups, per_config):
    qgroup, per = {}, {c: {} for c in per_config}
    i = 0
    for g, n in groups.items():
        for j in range(n):
            q = f"{g}{j}"
            qgroup[q] = g
            for c, fn in per_config.items():
                per[c][q] = {"hit": bool(fn(g, j)), "complete": bool(fn(g, j))}
    return {"k": 5, "channels": list(per_config), "per_query": per, "qgroup": qgroup}


def test_evaluate_applies_bonferroni_over_fixed_family_and_missing_is_not_run(tmp_path):
    fd = _fm({"paraphrase_hard": 40, "lexical": 40}, {"bm25": lambda g, j: g == "lexical" or j < 12, "dense": lambda g, j: g == "lexical" or j < 34,
                                                          "fused": lambda g, j: g == "lexical" or j < 30, "clip": lambda g, j: False})
    fp = _fm({"visual_only": 30}, {"bm25": lambda g, j: False, "dense": lambda g, j: False, "clip": lambda g, j: j < 27, "fused": lambda g, j: j < 3})
    (tmp_path / "fusion_dev").mkdir(); (tmp_path / "fusion_pixel_dev").mkdir()
    (tmp_path / "fusion_dev/fusion_matrix.json").write_text(json.dumps(fd))
    (tmp_path / "fusion_pixel_dev/fusion_matrix.json").write_text(json.dumps(fp))
    V = prereg.evaluate(tmp_path)
    assert V["H1"]["status"] == "PASS" and V["H2b"]["status"] == "PASS"       # +55 pts and +80 pts
    assert math.isclose(V["H1"]["p_adj"], min(1, 4 * V["H1"]["p"]))
    assert V["H2"]["best"] == "dense" and "H3" not in V and "H6" not in V        # nothing invented for missing artifacts


@pytest.mark.parametrize("h", list(prereg.HYPOTHESES))
def test_every_permitted_sentence_formats_with_the_slots_the_verdict_provides(h):
    full = dict(diff=12.3, lo=1.2, hi=20.1, n=40, p=0.01, p_adj=0.04, a_rate=70.0, b_rate=40.0, min_effect=10.0, best="dense", lex_diff=0.5, mde=28.0,
                wlo=55.0, whi=85.0, gain=45.0, ratio=22.0, vlm_s=9.1, tess_s=0.4, abs_unans=75.0, false_abs=10.0, n_un=12, n_ans=180, cost_h=3.0,
                kappa=0.7, klo=0.5, khi=0.85)
    full.update(ulo=40.0, uhi=90.0, flo=5.0, fhi=20.0, auc=0.85, pop_note="", recall=0.3, floor=0.5, scope_note="visual_only 1.00, conflict 0.00")
    for status, sent in prereg.HYPOTHESES[h]["sentences"].items():
        if sent:
            assert prereg.sentence_for(h, {**full, "status": status})


# ------------------------------------------------------------------------------------ report
def test_template_refuses_missing_values_and_lists_all_of_them():
    with pytest.raises(ReportError) as e:
        render_template("{{a}} and {{b:.1f}} and {{c}}", {"a": 1})
    assert "b" in str(e.value) and "c" in str(e.value)
    with pytest.raises(ReportError):
        render_template("{{a}}", {"a": None})                 # None is "not measured", never printed
    assert render_template("{{x:.1f}}%", {"x": 3.14159}) == "3.1%"


# ------------------------------------------------------------------------------------ tuning
def _pool(i, group, visual, rel_in_clip=False):
    bm = [(0, 1.0), (1, 0.9), (2, 0.8)]
    clip = [(5, 1.0), (6, 0.9)]
    return tuning.Pool(f"q{i}", group, {"bm25": bm, "dense": bm, "clip": clip}, {5} if rel_in_clip else {0}, [{5} if rel_in_clip else {0}], visual)


def test_router_uses_visual_weights_only_for_visual_queries():
    cfg = RetrieverConfig(fusion="router", router={"lexicon": ["chart"], "visual": {"bm25": 1.0, "dense": 1.0, "clip": 8.0}, "text": {"bm25": 1.0, "dense": 1.0, "clip": 0.0}})
    vis, txt = _pool(0, "g", True, True), _pool(1, "g", False, False)
    assert tuning.fuse(vis, cfg)[0] == 5 and tuning.fuse(txt, cfg)[0] == 0
    assert is_visual_query("What number is on the bar chart?", ["chart"]) and not is_visual_query("What is the fee?", ["chart"])


def test_config_json_roundtrip():
    c = RetrieverConfig(channels=("bm25", "dense"), fusion="minmax", weights={"dense": 2.0}, rrf_k=10)
    assert RetrieverConfig.from_json(c.to_json()) == c


def test_nested_cv_selects_only_on_train_folds(monkeypatch):
    pools = [_pool(i, "g" if i % 2 else "h", i % 2 == 1, i % 2 == 1) for i in range(40)]
    seen = []
    real = tuning._argmax
    monkeypatch.setattr(tuning, "_argmax", lambda train, grid, k: (seen.append({p.qid for p in train}), real(train, grid, k))[1])
    out = tuning.nested_cv(pools, tuning.global_grid(["bm25", "dense", "clip"]), tuning.default_config(["bm25", "dense", "clip"]), folds=5)
    assert len(seen) == 5 and all(len(s) == 32 for s in seen)                     # each search saw only the 32 outer-train queries
    held = [set(p.qid for p in pools) - s for s in seen]
    assert all(len(h) == 8 for h in held) and set().union(*held) == {p.qid for p in pools} and out["n"] == 40   # every query held out exactly once


def test_nested_estimate_is_not_more_optimistic_than_naive_selection_on_noise():
    rng = random.Random(1)
    pools = []
    for i in range(60):   # pure noise: relevance is unrelated to any channel
        lists = {c: [(j, 1 - j / 10) for j in rng.sample(range(10), 6)] for c in ("bm25", "dense", "clip")}
        rel = {rng.randrange(10)}
        pools.append(tuning.Pool(f"q{i}", "g", lists, rel, [rel], False))
    ch = ["bm25", "dense", "clip"]
    grid, default = tuning.global_grid(ch), tuning.default_config(ch)
    naive = tuning._obj(pools, tuning._argmax(pools, grid, 5), 5) - tuning._obj(pools, default, 5)
    nested = tuning.nested_cv(pools, grid, default, folds=5)["gain_vs_default_pts"] / 100
    assert naive > 0 and nested < naive          # selection on noise looks like a win in-sample, and the nested estimate removes it


# -------------------------------------------------------------------------------------- gate
def test_higher_hallucination_cost_never_lowers_the_threshold():
    probs = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
    ans = [False, True, False, True, False, True, True, True, True, True]
    t1 = gate_curve(probs, ans, 1.0, 1.0)["operating_point"]["threshold"]
    t3 = gate_curve(probs, ans, 3.0, 1.0)["operating_point"]["threshold"]
    t10 = gate_curve(probs, ans, 10.0, 1.0)["operating_point"]["threshold"]
    assert t1 <= t3 <= t10 and t10 > t1
    op = gate_curve(probs, ans, 3.0, 1.0)["operating_point"]
    assert op["n_unanswerable"] == 3 and op["n_answerable"] == 7


def test_gate_calibration_refuses_test_queries():
    from documind.evaluation.ablations import calibrate_gate_dev

    with pytest.raises(ValueError, match="non-dev"):
        calibrate_gate_dev(None, [Query("q", "t", "?", True, split="test")])


# ------------------------------------------------------------------------------------- power
def test_power_behaviour():
    assert paired_power(42, 0.4, 0.05) < 0.15 and paired_power(42, 0.4, 0.30) > 0.8   # +5 pts at n=42 is undetectable; +30 is not
    assert paired_power(100, 0.4, 0.15) > paired_power(40, 0.4, 0.15)
    assert math.isnan(paired_power(40, 0.1, 0.2)) and mde(12, 0.2) is None


# ---------------------------------------------------------------------------- full rehearsal
def test_full_protocol_rehearsal_on_standins():
    import importlib.util

    spec = importlib.util.spec_from_file_location("rehearse", Path(__file__).resolve().parents[1] / "scripts" / "rehearse_protocol.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    assert m.main() == 0
