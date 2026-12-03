"""Rehearse the whole pre-registered protocol on offline stand-in models in a temp dir and ASSERT the integrity guarantees.

Verifies the MACHINERY (power gate, freeze, seal-as-git-gate, canary, dev-only tuning, H2b-gated router, ledger, strict report), not model
quality: every number here comes from stand-ins and is meaningless. Run before the real run:  python scripts/rehearse_protocol.py
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main(keep: bool = False) -> int:
    work = Path(tempfile.mkdtemp(prefix="documind_rehearsal_"))
    env = {**os.environ, "PYTHONPATH": str(ROOT), "PYTHONWARNINGS": "ignore"}

    def run(*args, fail=False, script=None):
        cmd = [sys.executable, str(ROOT / "scripts" / script)] if script else [sys.executable, "-m", "documind", *args]
        r = subprocess.run(cmd, cwd=work, env=env, capture_output=True, text=True)
        out = r.stdout + r.stderr
        assert (r.returncode != 0) == fail, f"{'expected failure but succeeded' if fail else 'failed'}: {args or script}\n{out}"
        return out

    git = lambda *a: subprocess.run(["git", "-c", "user.email=t@t", "-c", "user.name=t", *a], cwd=work, capture_output=True, text=True, check=True)
    S = ["--embedders", "stub", "--with-hard"]
    ok = lambda msg: print("  ok  " + msg)
    ledger = work / "bench/test_runs.jsonl"

    run("eval", "make-corpus", "--out", "data/synth", "--hard-systems", "8", "--hard-tables", "20", "--hard-forms", "10", "--hard-charts", "10")
    assert "froze" in run("bench", "split", "--hard", "data/synth/paraphrase_hard.jsonl")
    run("bench", "split", "--hard", "data/synth/paraphrase_hard.jsonl", fail=True); ok("re-freezing an existing split is refused")

    # ---- 4.2 power gate: the underpowered hypotheses surface BEFORE the seal
    run("bench", "prereg-write", fail=True); ok("prereg-write refuses until `bench power` has been run")
    out = run("bench", "power", "--hard", "data/synth/paraphrase_hard.jsonl")
    assert "UNDERPOWERED without a recorded reason" in out and "H2" in out and "H5p" in out
    run("bench", "prereg-write"); run("bench", "seal", fail=True); ok("seal refuses while an underpowered hypothesis has no recorded reason")
    run("bench", "power", "--hard", "data/synth/paraphrase_hard.jsonl", "--allow-underpowered", "H1=true effect expected large; reported with CI",
        "--allow-underpowered", "H2=registered as expected INCONCLUSIVE")
    run("bench", "prereg-write")
    text = (work / "PHASE3_PREREG.md").read_text(encoding="utf-8")
    assert "registered as expected INCONCLUSIVE" in text and "[CAVEAT]" in text and "DESCRIPTIVE" in text
    run("bench", "seal"); ok("pre-registration sealed (allowances + sentences + split blob recorded)")
    git("init"); git("add", "bench", "PHASE3_PREREG.md"); git("commit", "-m", "freeze + seal")
    run(script="check_seal.py"); ok("check_seal passes on the sealed, committed state")

    # ---- 4.1 canary: dedicated corpus, never touches bench/ledger
    out = run("canary", "--embedders", "stub", "--vision", "tesseract", "--llm", "extractive", "--out", "canary")
    assert "CANARY PASSED" in out and not ledger.exists(); ok("canary passes on stand-ins and leaves the test ledger untouched")

    out = run("eval", "tune-fusion", *S, "--vision", "tesseract", fail=True)
    assert "router classifier audit is missing" in out; ok("tune-fusion refuses before the router audit (recall floor) exists")
    run("eval", "fusion-matrix", *S, "--vision", "tesseract", "--split", "dev", "--out", "reports/fusion_dev")
    run("eval", "fusion-matrix", *S, "--vision", "none", "--no-alt", "--split", "dev", "--out", "reports/fusion_pixel_dev")
    out = run("eval", "router-audit", "--with-hard")
    clf = json.loads((work / "reports/router_classifier_audit.json").read_text(encoding="utf-8"))
    assert clf["floor"]["ok"] and clf["floor"]["recall"] == 1.0 and clf["scope"]["visual_only"]["in_scope"] and not clf["scope"]["lexical"]["in_scope"] and "scope" in out
    ok("router audit: recall floor MET on visual_only (H2b is testable); the router is OUT of scope on the chart population")
    run("eval", "tune-fusion", *S, "--vision", "tesseract", "--out", "reports/fusion_tuned.json")
    tuned = json.loads((work / "reports/fusion_tuned.json").read_text(encoding="utf-8"))
    assert tuned["split"] == "dev" and tuned["selected"] in ("global", "router") and "selection_reason" in tuned
    ad = tuned["router_adoption"]
    assert set(ad["conditions"]) == {"H2b_passed", "recall_floor_met_on_visual_only", "beats_tuned_global_by_margin", "paired_test_significant"}
    assert ad["adopted"] == (tuned["selected"] == "router") and (ad["adopted"] or ad["reasons"]) and ad["router_vs_global"]["margin_pts"] == 3.0
    assert tuned["router_scope"]["visual_only"]["in_scope"] and "hits" not in tuned["router"]["nested"]
    ok(f"adoption rule applied with margin + paired test; selected={tuned['selected']} ({tuned['selection_reason']})")
    run("eval", "calibrate-gate", *S, "--vision", "tesseract", "--out", "reports/dev_real")
    gc = json.loads((work / "reports/dev_real/gate_curve.json").read_text(encoding="utf-8"))
    assert gc["cost_ratio"]["hallucination"] == 3.0 and len(gc["probs"]) == len(gc["answerable"]) > 0; ok("gate curve stores probabilities for the H5' AUC")
    run("eval", "vision-ablate", "--split", "dev", "--backends", "tesseract", "--out", "reports/vision")

    # ---- 4.3 / 4.4 / 4.5 sensitivity tools (dev only)
    out = run("eval", "router-confusion", "--with-hard")
    rc = json.loads((work / "reports/router_confusion.json").read_text(encoding="utf-8"))
    assert "visual_chart" in rc["confusion"]["image_types"] and rc["confusion"]["image_types"]["visual_chart"]["routed"] == 0 and "no lexicon word occurs" in out
    assert rc["candidates"]["plan_augmentation"]["recall_by_type"]["visual_chart"] == 0.0; ok("router confusion: chart recall 0 diagnosed as 'no lexicon word present'; the plan's chart-word augmentation changes nothing")
    run("eval", "gate-utility")
    gu = json.loads((work / "reports/gate_utility.json").read_text(encoding="utf-8"))
    assert gu["stable_interval"][0] <= 3 <= gu["stable_interval"][1] and len(gu["table"]) == 5; ok("gate utility: stable interval around the reference cost ratio computed")
    out = run("eval", "citation-structure", *S, "--vision", "tesseract", "--out", "reports/citstruct")
    cs = json.loads((work / "reports/citstruct/citation_structure.json").read_text(encoding="utf-8"))
    cs = cs["strategies"]; cs = {k: v for k, v in cs.items()}
    assert set(cs) == {"fixed", "semantic", "layout"} and cs["layout"]["top1_covers"] > cs["fixed"]["top1_covers"]
    ok("structural citation ceiling (bm25-only): layout > fixed, no LLM involved")
    out = run("eval", "chunking-answer-ablation", *S, "--vision", "tesseract", "--out", "reports/chunk_answer")
    ca = json.loads((work / "reports/chunk_answer/chunking_answer.json").read_text(encoding="utf-8"))
    assert len(ca["paired"]) == 6 and "plumbing only" in out and not ledger.exists(); ok("answer-side chunking harness ran (extractive stand-in) on dev without touching the ledger")
    out = run("bench", "revalidate-baselines", "--hard", "data/synth/paraphrase_hard.jsonl", "--tag", "x_", "--out", "baselines_x")
    bx = json.loads((work / "baselines_x/offline_x_hard.json").read_text(encoding="utf-8"))
    assert bx["fingerprint"]["n"] > 0 and len(bx["fingerprint"]["sha256"]) == 64; ok("baselines are regenerated bound to the benchmark's SHA-256")
    out = run("gate-check", fail=True)
    assert "CLOSED" in out and "stand-in components" in out and "not locked" in out and "no real-model dev run" in out and "run, not to build" in out
    ok("the real-model gate is CLOSED on stand-ins and lists exactly what is missing")
    out = run("eval", "lexicon-ablate", "--with-hard")
    audit = json.loads((work / "reports/router_audit.json").read_text(encoding="utf-8"))
    assert audit["range"]["f1_min"] <= audit["baseline"]["f1"] <= audit["range"]["f1_max"] and "gain_min" in audit["range"] and "F1" in out
    run("eval", "router-audit", "--with-hard")
    out = run("eval", "qto-cv", *S, "--vision", "tesseract")
    q = json.loads((work / "reports/qto_cv.json").read_text(encoding="utf-8"))
    assert "held-out type" in out and q["n"] > 0 and len(q["types"]) >= 8 and "tuned_vs_best_single" in q and q["stub_models"] is True
    out = run("eval", "overlap-regress", "--with-hard")
    r = json.loads((work / "reports/overlap_regression.json").read_text(encoding="utf-8"))
    assert "partial effect" in out and r["n_queries"] > 50 and "fused:overlap" in r["coefficients"]
    assert not ledger.exists(); ok("router audit, lexicon ablation, QTO-CV and overlap regression ran on dev without touching the test ledger")

    run("eval", "run", *S, "--vision", "tesseract", "--split", "dev", "--out", "reports/dev_run")
    run("eval", "run", *S, "--vision", "tesseract", "--strategy", "fixed", "--split", "dev", "--out", "reports/dev_fixed")
    split = json.loads((work / "bench/split_v1.json").read_text(encoding="utf-8"))["assignment"]
    traced = {json.loads(l)["qid"] for l in (work / "reports/dev_run/traces.jsonl").read_text(encoding="utf-8").splitlines()}
    assert traced and all(split[q] == "dev" for q in traced); ok("a dev run executed zero test queries")
    d = run("eval", "delta", "--a", "reports/dev_run", "--b", "reports/dev_fixed", "--out", "delta.md")
    assert "Paired delta" in d and "p |" in d; ok("paired delta table (per metric, per type) with the pre-registered overestimate flag")
    assert not ledger.exists()

    assert "--allow-test" in run("eval", "fusion-matrix", *S, "--vision", "none", "--split", "test", "--out", "reports/x", fail=True); ok("ablations on test need --allow-test")
    out = run("report", "build", "--runs", "reports", fail=True)
    assert "REFUSING" in out and "missing" in out; ok("report build refuses an incomplete run (no placeholder numbers)")

    cfg = ["--config", "reports/fusion_tuned.json", "--gate", "reports/dev_real/gate.json"]
    run("eval", "run", *S, "--vision", "tesseract", "--llm", "extractive", "--split", "test", *cfg, "--out", "reports/test_real")
    led = [json.loads(l) for l in ledger.read_text(encoding="utf-8").splitlines()]
    assert len(led) == 1 and led[0]["full"] is True; ok("exactly one full test run recorded in the ledger")
    run(script="check_seal.py"); ok("check_seal still passes after exactly one test run")
    cost = json.loads((work / "reports/test_real/cost.json").read_text(encoding="utf-8"))
    assert cost["n_queries"] > 0 and cost["index_bytes"] > 0; ok("cost accounting written")
    run("bench", "seal", fail=True); run("bench", "split", "--hard", "data/synth/paraphrase_hard.jsonl", "--force", fail=True); ok("cannot re-seal or re-split after the test set was touched")
    run("eval", "judge-sheet", "--run", "reports/test_real", "--n", "20")
    head = (work / "reports/test_real/judge/human_sheet.csv").read_text(encoding="utf-8").splitlines()[0]
    assert "human_answer" in head and not any(w in head.lower() for w in ("judge", "rule", "model", "score", "qid", "type", "channel")) and head.startswith("row_id"); ok("judge sheet is blind (no model names, scores, channels, qids or types; opaque row ids)")
    man = json.loads((work / "reports/test_real/judge/sheet_manifest.json").read_text(encoding="utf-8"))
    assert man["min_per_type"] >= 1 and "stratified" in man["method"] and man["sheet_sha256"]; ok("judge sheet is stratified by type and its manifest/hash are recorded")
    assert "locked" in run("eval", "judge-sheet", "--run", "reports/test_real", "--n", "20", fail=True); ok("an exported judge sheet is locked (re-export refused)")
    _o = run("eval", "run", *S, "--vision", "none", "--split", "all", "--out", "reports/all_x", fail=True); assert "would spend the held-out set" in _o, _o[-600:]; ok("`--split all` cannot spend the test set silently")
    r0 = run("eval", "run", *S, "--vision", "tesseract", "--llm", "extractive", "--split", "test", *cfg, "--out", "reports/test_real"); ok("re-running the SAME out dir (resume) is allowed and does not re-spend")
    assert len(ledger.read_text(encoding="utf-8").splitlines()) == 1

    out = run("report", "build", "--runs", "reports", fail=True)
    assert "stand-in" in out; ok("report build refuses stand-in-model runs by default")
    run("report", "build", "--runs", "reports", "--draft", "--allow-stub", "--out", "SAMPLE.md")
    md = (work / "SAMPLE.md").read_text(encoding="utf-8")
    assert "STAND-IN MODELS" in md and "NOT RUN" in md and "exactly one full test run" in md and "[DRAFT]" in md and "Metrics are on a synthetic corpus" in md and "(H3: not yet run.)" in md
    assert "no pass/non-pass summary is claimed" in md; ok("draft report: bannered, NOT RUN rows, pitch ALWAYS generated and stamped DRAFT, caveat carries the lexicon range")

    # ---- 4.8 the seal is a gate: a second test run and each kind of tampering REFUSES the build
    out = run("eval", "run", *S, "--vision", "tesseract", "--llm", "extractive", "--split", "test", *cfg, "--out", "reports/test_second", fail=True)
    assert "REFUSING" in out and "--exploratory" in out and not (work / "reports/test_second/traces.jsonl").exists(); ok("a SECOND test run is REFUSED (not merely labelled)")
    run("eval", "run", *S, "--vision", "tesseract", "--llm", "extractive", "--split", "test", *cfg, "--out", "reports/test_second", "--exploratory")
    assert json.loads(ledger.read_text(encoding="utf-8").splitlines()[-1]).get("exploratory") is True; ok("--exploratory overrides, and the ledger entry is flagged")
    out = run("report", "build", "--runs", "reports", "--draft", "--allow-stub", "--out", "SAMPLE2.md", fail=True)
    assert "2 full test runs" in out and "--exploratory" in out; ok("a second full test run makes `report build` REFUSE")
    assert "2 full test runs" in run(script="check_seal.py", fail=True); ok("check_seal (the CI gate) fails on a second test run")
    run("report", "build", "--runs", "reports", "--draft", "--allow-stub", "--exploratory", "--out", "SAMPLE2.md")
    md2 = (work / "SAMPLE2.md").read_text(encoding="utf-8")
    assert "EXPLORATORY" in md2 and "PRE-REGISTRATION NOT INTACT" in md2; ok("--exploratory builds, with every verdict labelled EXPLORATORY")

    sp = work / "bench/split_v1.json"
    doc = json.loads(sp.read_text(encoding="utf-8"))
    doc["counts"] = {"dev": 1, "test": 1}                      # a field NOT covered by the logical split hash
    sp.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    assert "sealed git blob" in run(script="check_seal.py", fail=True); ok("an edit invisible to the logical split hash is caught by the git blob gate")
    git("checkout", "--", "bench/split_v1.json")
    assert "sealed git blob" not in run(script="check_seal.py", fail=True); ok("`git checkout` restores the sealed split (blob gate clears)")

    p = work / "PHASE3_PREREG.md"
    p.write_text(p.read_text(encoding="utf-8") + "\nedited after seal\n", encoding="utf-8")
    assert "modified after it was sealed" in run(script="check_seal.py", fail=True); ok("post-seal edit of the pre-registration is detected")

    b = work / "data/synth/benchmark.jsonl"
    b.write_text(b.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    out = run("eval", "run", *S, "--vision", "none", "--split", "dev", "--out", "reports/after_edit", fail=True)
    assert "changed since the split was frozen" in out; ok("an edited benchmark is rejected by the frozen split")
    print(f"\nrehearsal PASSED (workdir {work})" if keep else "\nrehearsal PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main(keep="--keep" in sys.argv))
