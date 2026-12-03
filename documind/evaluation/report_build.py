"""Portfolio generator that refuses to emit a number it was not given.

* Every numeric slot is a template variable resolved from run artifacts; a missing value raises ReportError listing all missing slots.
* Integrity (sealed? edited since? split blob = committed blob? sealed sentences = current code? how many full test runs?) is computed from files.
  Any violation makes the build REFUSE, unless --exploratory, in which case every verdict is labelled EXPLORATORY.
* The pitch is always GENERATED from the verdict clauses + a fixed caveat carrying the router-lexicon sensitivity range; it is never hand-written.
  If any hypothesis has not run it is stamped DRAFT and the missing clauses say so (no numbers are invented).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from documind.evaluation.prereg import CAVEAT, FILES, HYPOTHESES, MIN_N_VERDICT, clause_block, evaluate, sentence_for
from documind.evaluation.split import final_test_runs, git_blob_hash, git_index_blob, read_ledger, sha256_file


class ReportError(RuntimeError):
    pass


_SLOT = re.compile(r"\{\{\s*([\w.]+)(?::([^}]+))?\s*\}\}")


def render_template(tmpl: str, slots: dict) -> str:
    missing = sorted({m.group(1) for m in _SLOT.finditer(tmpl) if m.group(1) not in slots or slots[m.group(1)] is None})
    if missing:
        raise ReportError("missing values for template slots: " + ", ".join(missing))
    return _SLOT.sub(lambda m: format(slots[m.group(1)], m.group(2) or ""), tmpl)


OPEN = ("DocuMind v2 is a multimodal RAG system whose evaluation harness is the deliverable. On a {{n_total}}-query benchmark with a frozen dev/test split "
        "(hash {{split8}}) and pre-registered hypotheses, it reports per-query-type retrieval metrics with confidence intervals and paired significance tests; "
        "on the held-out test split it reached {{hit:.0f}}% evidence hit@{{k}} [{{hit_lo:.0f}}, {{hit_hi:.0f}}] and {{acc:.0f}}% answer accuracy [{{acc_lo:.0f}}, {{acc_hi:.0f}}].")
CLOSE = "Every failure is attributed to the earliest pipeline stage that caused it; {{n_nonpass}} pre-registered hypothesis(es) did not pass ({{nonpass}}) and are reported as such."
ORDER = ["H1", "H2", "H2b", "H3", "H4", "H5", "H5p", "H6"]


def integrity(prereg: Path, seal: Path, split: Path, bench_files: list[Path], ledger_path: Path, run_meta: dict | None = None, kappa: dict | None = None,
              lock: Path = Path("models.lock.json")) -> dict:
    """``run_meta``: the TEST run's run_meta.json (its recorded prompt hashes must equal the sealed ones). ``kappa``: kappa.json (the judge it measured
    must be the sealed judge). Both optional: when absent, only the current code is compared with the seal."""
    from documind.evaluation.prompt_seal import JUDGE_KEYS, current_prompt_hashes, mismatches

    problems, notes = [], []
    s: dict = {}
    if not seal.exists():
        problems.append("pre-registration was never sealed (`bench seal`): every verdict is exploratory")
    else:
        s = json.loads(seal.read_text(encoding="utf-8"))
        if Path(prereg).exists():
            text = Path(prereg).read_text(encoding="utf-8")
            if sha256_file(prereg) != s["prereg_sha256"]:
                problems.append("PHASE3_PREREG.md was modified after it was sealed")
            if clause_block() not in text:
                problems.append("the permitted sentences in the sealed document differ from the sentences in the current code (a clause was edited after the seal)")
        else:
            problems.append("PHASE3_PREREG.md is missing")
        if split.exists():
            if json.loads(split.read_text(encoding="utf-8")).get("split_hash") != s["split_hash"]:
                problems.append("the split changed after the seal")
            want = s.get("split_git_blob")
            if want:
                wt, idx = git_blob_hash(split), git_index_blob(split)
                if wt != want:
                    problems.append("the split file's content differs from the sealed git blob hash")
                if idx is None:
                    notes.append("split file is not tracked by git here: the seal cannot be enforced against a re-checkout (commit bench/)")
                elif idx != want:
                    problems.append("the COMMITTED split (git ls-files -s) differs from the sealed blob hash")
        for f in bench_files:
            if f.exists() and s.get("benchmark_files", {}).get(f.name) and sha256_file(f) != s["benchmark_files"][f.name]:
                problems.append(f"{f.name} changed after the seal")
        # prompts and decoding: the code as it is NOW, the test run as it ran, and the judge that produced kappa must all equal the sealed values
        sealed_ph = s.get("prompt_hashes")
        problems += [f"prompt seal: {m}" for m in mismatches(sealed_ph)]
        if sealed_ph and run_meta:
            rp = run_meta.get("prompt_hashes")
            if not rp:
                problems.append("prompt seal: the test run did not record its prompt hashes (run it with the sealed code)")
            else:
                problems += [f"prompt seal: the TEST RUN used different prompts than were sealed: {m}" for m in mismatches(sealed_ph, rp)]
        if sealed_ph and kappa:
            kp = kappa.get("prompt_hashes")
            if not kp:
                problems.append("prompt seal: kappa.json does not record the judge's prompt hashes (re-run `eval judge-run` and `judge-kappa`)")
            else:
                problems += [f"prompt seal: kappa was computed with a different judge than was sealed: {m}" for m in mismatches(sealed_ph, kp, JUDGE_KEYS)]
        if s.get("model_lock_sha256"):
            if not Path(lock).exists() or sha256_file(lock) != s["model_lock_sha256"]:
                problems.append("models.lock.json changed after the seal (the sealed model revisions are no longer the locked ones)")
        else:
            notes.append("the seal was written before `lock-models`: model revisions are not part of the seal (the real-model gate stays closed until you lock, then re-seal)")
    finals = final_test_runs(read_ledger(ledger_path))
    if len(finals) == 0:
        notes.append("no full test run recorded yet")
    elif len(finals) == 1:
        notes.append("exactly one full test run recorded (as pre-registered)")
    else:
        problems.append(f"{len(finals)} full test runs recorded; the pre-registration allows exactly one")
    return {"valid": not problems, "problems": problems, "notes": notes, "n_test_touches": len(read_ledger(ledger_path)), "sealed_at": s.get("sealed_at")}


def _load(runs: Path, key: str):
    p = Path(runs) / FILES[key]
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def build_portfolio(runs: Path, prereg: Path, seal: Path, split: Path, ledger: Path, bench_files: list[Path], allow_stub: bool = False, draft: bool = False, exploratory: bool = False) -> str:
    runs = Path(runs)
    V = evaluate(runs)
    meta = _load(runs, "test_meta") or {}
    A = _load(runs, "test_analysis")
    audit = _load(runs, "router_audit")
    stub = bool(meta.get("stub_models"))
    if stub and not allow_stub:
        raise ReportError("the test run used offline stand-in models; refusing to build a portfolio from it (use --allow-stub for a clearly-bannered pipeline sample)")
    integ = integrity(prereg, seal, split, bench_files, ledger, run_meta=meta or None, kappa=_load(runs, "kappa"))
    if not integ["valid"] and not exploratory:
        raise ReportError("pre-registration integrity violated:\n  - " + "\n  - ".join(integ["problems"]) + "\n(re-run with --exploratory to build a report whose verdicts are labelled EXPLORATORY)")
    absent = [h for h in ORDER if h not in V]
    if A is None:
        absent.append("test_real/analysis.json")
    if audit is None:
        absent.append("router_audit.json (run `eval lexicon-ablate`)")
    if meta.get("n_failed"):
        absent.append(f"{meta['n_failed']} test quer{'y' if meta['n_failed'] == 1 else 'ies'} FAILED to run ({', '.join(meta.get('failed_qids', [])[:5])}{' ...' if meta['n_failed'] > 5 else ''}); re-run the same `eval run` command to resume")
    if meta.get("vision_failed"):
        absent.append(f"vision extraction failed for {meta['vision_failed']} image(s) in the test run")
    if A is not None and not stub and not meta.get("model_revisions"):
        absent.append("model revisions (run `lock-models` BEFORE the test run so run_meta records them)")
    if absent and not draft:
        raise ReportError("cannot build a final portfolio; missing: " + ", ".join(absent) + " (use --draft for a NOT-RUN skeleton without numbers)")
    expl = not integ["valid"]
    md = ["# DocuMind: portfolio summary (generated)", ""]
    if stub:
        md += ["> **STAND-IN MODELS: pipeline sample only. Every number below is invalid as a result. Do not quote.**", ""]
    if expl:
        md += ["> **PRE-REGISTRATION NOT INTACT: the verdicts below are EXPLORATORY, not confirmatory.**"] + [f"> - {p}" for p in integ["problems"]] + [""]
    if absent:
        md += ["> **DRAFT: incomplete run; missing " + ", ".join(absent) + ".**", ""]
    sp = json.loads(split.read_text(encoding="utf-8")) if split.exists() else {}
    md += ["## Provenance", "", f"- split hash: `{sp.get('split_hash', 'n/a')}` (dev {sp.get('counts', {}).get('dev', '?')} / test {sp.get('counts', {}).get('test', '?')})",
           f"- pre-registration sealed: {integ['sealed_at'] or 'NO'}; " + "; ".join(integ["notes"]),
           f"- text embedder `{meta.get('text_embedder')}`, clip `{meta.get('clip_embedder')}`, vision `{meta.get('vision')}`, LLM `{meta.get('llm')}`",
           f"- model revisions: `{json.dumps(meta.get('model_revisions') or {})}`" + ("" if meta.get("model_revisions") else "  (NOT LOCKED: run `lock-models`)"),
           "- decoding: " + (f"temperature {meta['determinism']['temperature']:g}, seed {meta['determinism']['seed']} on the answerer, VLM and judge; {meta['determinism']['note'].split(': ', 1)[-1]}" if meta.get("determinism") else "NOT RECORDED"),
           "- prompts: " + (("recorded; " + ("no seal to compare with" if not integ["sealed_at"] else "DIFFERENT from the sealed hashes (see the integrity banner)" if any("prompt seal" in p for p in integ["problems"]) else "equal to the sealed hashes")) if meta.get("prompt_hashes") else "NOT RECORDED"), ""]
    md += ["## Pre-registered verdicts", "", "| hypothesis | status | key numbers |", "|---|---|---|"]
    nums = lambda h, v: {"H1": f"diff {v.get('diff', 0):+.1f} pts [{v.get('lo', 0):.1f}, {v.get('hi', 0):.1f}], n={v.get('n')}", "H2": f"diff {v.get('diff', 0):+.1f} pts [{v.get('lo', 0):.1f}, {v.get('hi', 0):.1f}], n={v.get('n')}",
                         "H2b": f"diff {v.get('diff', 0):+.1f} pts [{v.get('lo', 0):.1f}, {v.get('hi', 0):.1f}], n={v.get('n')}", "H3": f"VLM {v.get('a_rate', 0):.0f}% vs Tesseract {v.get('b_rate', 0):.0f}%, n={v.get('n')}",
                         "H4": f"gain {v.get('gain', 0):+.0f} pts at {v.get('ratio', 0):.0f}x latency", "H5": f"abstain {v.get('abs_unans', 0):.0f}% / false-abstain {v.get('false_abs', 0):.0f}% (descriptive)",
                         "H5p": f"AUC {v.get('auc', 0):.2f} [{v.get('lo', 0):.2f}, {v.get('hi', 0):.2f}]", "H6": f"kappa_w {v.get('kappa', 0):.2f}"}[h]
    small = lambda v: f" (n={v.get('n', v.get('n_un', '?'))} < {MIN_N_VERDICT}: too few observations for PASS/FAIL)" if v.get("n_small") else ""
    for h in ORDER:
        md.append(f"| {h}: {HYPOTHESES[h]['title']} | " + (f"**{'EXPLORATORY ' if expl else ''}{V[h]['status']}** | {nums(h, V[h])}{small(V[h])} |" if h in V else "NOT RUN | |"))
    md += [""]
    for h in ORDER:
        if h in V:
            try:
                md.append(f"- **{h}.** " + sentence_for(h, V[h]))
            except KeyError as e:
                raise ReportError(f"verdict for {h} lacks the slot {e}")
    kp = _load(runs, "kappa")
    if "H6" in V and kp and kp.get("sheet"):
        sh = kp["sheet"]
        md += ["", f"H6 sheet: n={sh['n']} graded rows, {len(sh['chosen_by_type'])} query types (min {sh['min_per_type']}, max {sh['max_per_type']} per type; {sh['method']}). "
               "The pooled kappa is over this stratified design; per-type kappa is underpowered and NOT reported (per-type exact agreement is in judge_calibration.md)."]
    if "H3" in V and V["H3"].get("by_population"):
        md += ["", "H3 by chart population (Wilson): " + "; ".join(f"{g}: {x['rate']:.0f}% [{x['lo']:.0f}-{x['hi']:.0f}], n={x['n']}" for g, x in V["H3"]["by_population"].items())]
    if A is not None:
        o = A["overall"]
        pc = lambda c: f"{100 * c['mean']:.1f}% [{100 * c['lo']:.0f}-{100 * c['hi']:.0f}]" if c else "n/a"
        md += ["", "## Held-out test split (single pass)", "", "| metric | value |", "|---|---|"]
        for key, name in (("hit", "evidence hit@k"), ("complete", "complete evidence@k"), ("answer_accuracy", "answer accuracy"), ("citation_correct", "citation correct"),
                          ("abstain_on_unanswerable", "abstained on unanswerable"), ("false_abstain_rate", "false abstention")):
            md.append(f"| {name} | {pc(o.get(key))} |")
        md += ["", "Failure taxonomy (test): " + ", ".join(f"{k} {v}" for k, v in sorted(A["taxonomy"].items(), key=lambda kv: -kv[1])), "",
               "Test results are descriptive: the test split is too small to confirm small effects (see the power table in the pre-registration)."]
    if audit:
        b, r, B = audit["baseline"], audit["range"], audit["B_random_replacement"]
        md += ["", "## Router sensitivity (lexicon ablation)", "",
               f"- classifier F1 {b['f1']:.2f} (precision {b['precision']:.2f}, recall {b['recall']:.2f}); leave-one-keyword-out range [{r['f1_min']:.2f}, {r['f1_max']:.2f}]; random same-size lexicons mean {B['f1_mean']:.2f} (5-95%: {B['f1_p05']:.2f}-{B['f1_p95']:.2f})"]
        if "gain_min" in r:
            md.append(f"- simulated router gain over plain RRF across lexicon perturbations: {r['gain_min']:+.1f} to {r['gain_max']:+.1f} pts (null with random lexicons: {B.get('gain_p05', float('nan')):+.1f} to {B.get('gain_p95', float('nan')):+.1f})")
    C = _load(runs, "test_cost")
    if C:
        md += ["", "## Cost (test pass)", "", f"- {C['n_queries']} queries; wall time {C['wall_s_total'] / 60:.1f} min total, {C['wall_s_mean']:.2f}s mean, {C['wall_s_p95']:.2f}s p95 per query",
               f"- LLM tokens: {C['llm_tokens']['prompt_tokens']} prompt / {C['llm_tokens']['output_tokens']} output",
               f"- image extraction: {C['vision']['n_images']} images, {C['vision']['latency_s_total']:.1f}s, {C['vision']['tokens_total']} tokens", f"- index: {C['index_bytes'] / 1e6:.1f} MB"]
    T = _load(runs, "tuned")
    if T:
        md += ["", "## Fusion tuning (dev, nested CV)", "", f"- selected fusion: **{T.get('selected')}** ({T.get('selection_reason', '')})"]
        for name in ("global", "router"):
            if name in T:
                n = T[name]["nested"]
                md.append(f"- {name}: nested hit@{T['k']} {100 * n['tuned_hit']['mean']:.0f}% vs untuned default {100 * n['default_hit']:.0f}% ({n['gain_vs_default_pts']:+.1f} pts, p={n['p_vs_default']:.3f}, selection stable: {n['selection_stable']}; grid {T[name]['grid_size']})")
    # ---------------------------------------------------------------- the pitch: always generated, never written
    parts = []
    if A is not None:
        o = A["overall"]
        acc = o.get("answer_accuracy")
        if acc is None:
            raise ReportError("the test run has no answer accuracy; run it with --llm (retrieval-only runs cannot back the pitch)") if not draft else None
        slots = {"n_total": o["n"], "split8": (sp.get("split_hash") or "")[:8] or None, "k": meta.get("k"), "hit": 100 * o["hit"]["mean"], "hit_lo": 100 * o["hit"]["lo"], "hit_hi": 100 * o["hit"]["hi"],
                 "acc": 100 * acc["mean"] if acc else None, "acc_lo": 100 * acc["lo"] if acc else None, "acc_hi": 100 * acc["hi"] if acc else None}
        try:
            parts.append(render_template(OPEN, slots))
        except ReportError:
            parts.append("DocuMind v2 is a multimodal RAG system whose evaluation harness is the deliverable (held-out test numbers unavailable in this draft).")
    else:
        parts.append("DocuMind v2 is a multimodal RAG system whose evaluation harness is the deliverable (held-out test results not yet available).")
    for h in ORDER:
        parts.append(sentence_for(h, V[h]) if h in V else f"({h}: not yet run.)")
    present = [h for h in ORDER if h in V and V[h]["status"] not in ("PASS", "DESCRIPTIVE")]
    if all(h in V for h in ORDER):
        parts.append(render_template(CLOSE, {"n_nonpass": len(present), "nonpass": ", ".join(present) or "none"}))
    else:  # never claim "N hypotheses did not pass" when some have not been run: that count would be a statement about untested hypotheses
        parts.append("Not every pre-registered hypothesis has been run yet, so no pass/non-pass summary is claimed.")
    if audit:
        parts.append(render_template(CAVEAT.replace("{f1_lo:.2f}", "{{f1_lo:.2f}}").replace("{f1_hi:.2f}", "{{f1_hi:.2f}}").replace("{null_f1:.2f}", "{{null_f1:.2f}}"),
                                     {"f1_lo": audit["range"]["f1_min"], "f1_hi": audit["range"]["f1_max"], "null_f1": audit["B_random_replacement"]["f1_mean"]}))
    else:
        parts.append("Metrics are on a synthetic corpus whose queries and router lexicon were written by the same author; the router sensitivity range has not been measured.")
    tag = ("[DRAFT] " if absent else "") + ("[EXPLORATORY] " if expl else "") + ("[STAND-IN] " if stub else "")
    md += ["", "## Pitch (generated from verdict clauses; never hand-written)", "", "> " + tag + " ".join(p for p in parts if p)]
    return "\n".join(md) + "\n"
