import math

import pytest

from documind.evaluation.stats import cohens_kappa, holm, mcnemar_exact, paired_bootstrap, wilson


def test_wilson_known_values_and_edges():
    p, lo, hi = wilson(0, 20)
    assert p == 0 and lo == 0 and 0.10 < hi < 0.20           # (0, 0.161) for n=20: bootstrap would say [0,0]
    p, lo, hi = wilson(20, 20)
    assert hi == 1.0 and 0.80 < lo < 0.90
    p, lo, hi = wilson(7, 12)
    assert lo < p < hi and math.isclose(p, 7 / 12)


def test_mcnemar_exact_matches_hand_computation():
    a = [1] * 9 + [0] * 1 + [1] * 10
    b = [0] * 9 + [1] * 1 + [1] * 10   # 9 discordant a-only, 1 b-only: p = 2*(C(10,0)+C(10,1))/2^10
    r = mcnemar_exact(a, b)
    assert (r["only_a"], r["only_b"]) == (9, 1) and math.isclose(r["p"], 2 * 11 / 1024)
    assert mcnemar_exact([1, 0, 1], [1, 0, 1])["p"] == 1.0


def test_paired_bootstrap_detects_real_and_null_differences():
    real = paired_bootstrap([1] * 35 + [0] * 5, [0] * 25 + [1] * 15)  # 25 wins, 5 losses
    assert real["mean_diff"] > 0 and real["p"] < 0.05 and real["lo"] > 0 and real["wins"] > real["losses"]
    null = paired_bootstrap([1, 0] * 20, [0, 1] * 20)
    assert null["p"] > 0.5 and null["lo"] < 0 < null["hi"]


def test_holm_is_monotone_and_conservative():
    p = [0.01, 0.04, 0.03]
    adj = holm(p)
    assert all(a >= b for a, b in zip(adj, p)) and math.isclose(adj[0], 0.03) and max(adj) <= 1


def test_kappa_perfect_chance_and_weighted():
    L = ["wrong", "partial", "correct"]
    y = ["wrong", "partial", "correct"] * 10
    assert math.isclose(cohens_kappa(y, y, L)["kappa"], 1.0)
    rng_a = ["correct", "wrong"] * 20
    rng_b = ["correct", "correct", "wrong", "wrong"] * 10        # statistically independent of rng_a
    assert abs(cohens_kappa(rng_a, rng_b, L)["kappa"]) < 0.1
    # a one-step disagreement hurts less under quadratic weights than a two-step one
    a = ["wrong", "partial", "correct"] * 8
    near = ["partial", "correct", "correct"] * 8       # off by one step
    far = ["correct", "wrong", "wrong"] * 8            # off by one or two
    assert cohens_kappa(a, near, L, "quadratic")["kappa"] > cohens_kappa(a, far, L, "quadratic")["kappa"]
    # textbook 2x2 example: 20/5/10/15 -> kappa = 0.4
    y1 = ["y"] * 25 + ["n"] * 25
    y2 = ["y"] * 20 + ["n"] * 5 + ["y"] * 10 + ["n"] * 15
    assert math.isclose(cohens_kappa(y1, y2, ["y", "n"])["kappa"], 0.4, abs_tol=1e-9)


def test_delta_table_flags_overlapping_intervals(tmp_path):
    import json

    from documind.evaluation.report import build_delta

    def run(d, hit, lo, hi):
        d.mkdir()
        ci = lambda m, l, h, n=50: {"mean": m, "lo": l, "hi": h, "n": n}
        (d / "analysis.json").write_text(json.dumps({"overall": {"hit": ci(hit, lo, hi)}, "by_type": {"t": {"n": 50, "hit": ci(hit, lo, hi)}}}))
        (d / "run_meta.json").write_text(json.dumps({"text_embedder": d.name}))

    run(tmp_path / "a", 0.60, 0.46, 0.73); run(tmp_path / "b", 0.66, 0.52, 0.78)   # overlapping
    md = build_delta(tmp_path / "a", tmp_path / "b")
    assert "60% -> 66% (+6.0) ~" in md
    run(tmp_path / "c", 0.20, 0.11, 0.33); run(tmp_path / "d", 0.90, 0.80, 0.96)   # clearly different
    assert "20% -> 90% (+70.0) *" in build_delta(tmp_path / "c", tmp_path / "d")


def test_regression_gate_passes_on_equal_and_fails_on_drop(tmp_path):
    import json
    import subprocess
    import sys

    def write(path, hit, complete, doc):
        ci = lambda m: {"mean": m}
        path.write_text(json.dumps({"overall": {"hit": ci(hit), "complete": ci(complete), "doc_hit": ci(doc)}, "by_type": {"t": {"n": 10, "hit": ci(hit)}}}))

    base, same, worse = tmp_path / "b.json", tmp_path / "s.json", tmp_path / "w.json"
    write(base, 0.9, 0.85, 0.95); write(same, 0.9, 0.85, 0.95); write(worse, 0.84, 0.85, 0.95)   # hit drops 6 pts
    run = lambda cur: subprocess.run([sys.executable, "scripts/check_regression.py", str(base), str(cur)], capture_output=True, text=True, cwd=".")
    assert run(same).returncode == 0
    r = run(worse)
    assert r.returncode == 1 and "REGRESSION" in r.stdout
