"""Pre-registration: hypotheses, decision rules and permitted sentences, defined ONCE, in code.

`bench prereg-write` renders PHASE3_PREREG.md from these definitions and `bench seal` hashes it; `report build`
applies the SAME rules to the run artifacts. The document and the verdict logic therefore cannot drift apart.

Verdicts are three-state, because "not significant" is not "false":
  PASS          observed effect >= the pre-set minimum AND the paired 95% CI excludes 0 AND Bonferroni-adjusted p < .05 (fixed family of 4)
  FAIL          the paired 95% CI upper bound is BELOW the minimum effect (the effect is ruled out)
  INCONCLUSIVE  neither: the data cannot distinguish "no effect" from "an effect of the size we care about"
At this sample size INCONCLUSIVE is the expected outcome for small effects (see the power table); it is reported as such.
"""
from __future__ import annotations

import json
from pathlib import Path

from documind.evaluation.stats import mcnemar_exact, paired_bootstrap, wilson

ALPHA = 0.05
MIN_N_VERDICT = 10  # below this many paired observations a verdict can only be INCONCLUSIVE (a one-query "CI" collapses to a point and would otherwise yield FAIL = "effect ruled out"); with n=0 the hypothesis is NOT RUN
ROUTER_MARGIN_PTS = 3.0  # the router must beat the TUNED GLOBAL config by at least this many points (paired, nested CV, deployment index) to be adopted
COST_HALLUCINATION, COST_ABSTENTION = 3.0, 1.0  # a wrongly-answered unanswerable query costs 3x a wrongly-refused answerable one
VISUAL_LEXICON = ["chart", "graph", "plot", "bar", "bars", "screenshot", "screen", "figure", "image", "picture", "photo", "diagram",
                  "stamp", "stamped", "signature", "signed", "handwriting", "handwritten", "ticked", "checkbox", "logo", "icon", "drawn"]

HYPOTHESES = {
    "H1": dict(
        title="Dense retrieval beats BM25 on paraphrase-hard queries",
        test="paired exact McNemar on hit@5, group=paraphrase_hard, dev split: dense vs bm25",
        min_effect=0.10,
        bar="dense hit@5 exceeds BM25 by >= 10 pts (the plan's 58% vs 48%), paired CI excludes 0, adjusted p < .05",
        sentences={
            "PASS": "On paraphrase-hard queries a dense channel beat BM25 by {diff:.1f} pts [{lo:.1f}, {hi:.1f}] (dev, n={n}, adjusted p={p_adj:.3f}); BM25 reached {b_rate:.0f}% and dense {a_rate:.0f}%.",
            "FAIL": "A dense channel did not beat BM25 on paraphrase-hard queries: the paired 95% CI for the difference was [{lo:.1f}, {hi:.1f}] pts (dev, n={n}), which rules out the pre-set +{min_effect:.0f}-pt effect. The finding is that dense adds nothing on this corpus.",
            "INCONCLUSIVE": "The dense-vs-BM25 difference on paraphrase-hard queries was {diff:+.1f} pts [{lo:.1f}, {hi:.1f}] (dev, n={n}); the data neither confirm nor rule out the pre-set +{min_effect:.0f}-pt effect (underpowered).",
        }),
    "H2": dict(
        title="Uniform RRF fusion beats the best single channel on the hard split",
        test="paired exact McNemar on hit@5, group=paraphrase_hard, dev: fused (plain RRF k=60) vs the best single channel chosen on dev",
        min_effect=0.05,
        bar="fused exceeds best single channel by >= 5 pts, paired CI excludes 0, adjusted p < .05. EXPECTED INCONCLUSIVE at this n (power ~5% for +5 pts); a PASS is only observable if the true effect is large",
        sentences={
            "PASS": "On paraphrase-hard queries, RRF fusion beat the best single channel ({best}) by {diff:.1f} pts [{lo:.1f}, {hi:.1f}], adjusted p={p_adj:.3f} (dev, n={n}); on lexical queries fused vs BM25 differed by {lex_diff:+.1f} pts, so fusion is justified by the hard split, not the easy one.",
            "FAIL": "Uniform RRF did not beat the best single channel ({best}) on paraphrase-hard queries: the paired 95% CI [{lo:.1f}, {hi:.1f}] pts (dev, n={n}) rules out a +{min_effect:.0f}-pt gain.",
            "INCONCLUSIVE": "Uniform RRF differed from the best single channel ({best}) by {diff:+.1f} pts [{lo:.1f}, {hi:.1f}] on paraphrase-hard queries (dev, n={n}); at this sample size the comparison could only detect gains of roughly {mde:.0f} pts or more, so no claim is made about fusion in either direction.",
        }),
    "H2b": dict(
        title="Plain RRF underperforms CLIP alone on pixel-only queries",
        test="paired exact McNemar on hit@5, group=visual_only, dev, pixel-only index (no caption, no OCR, no heading path): clip vs fused",
        min_effect=0.05,
        bar="CLIP alone exceeds fused by >= 5 pts, paired CI excludes 0, adjusted p < .05. H2b is measured on the worst-case pixel-only index, so it is a DIAGNOSTIC that makes the router a candidate; the router is SELECTED only if H2b PASSES AND its nested-CV dev hit@5 on the DEPLOYMENT index (captions + VLM text kept) exceeds the tuned global config's",
        sentences={
            "PASS": "On pixel-only queries, CLIP alone beat plain RRF by {diff:.1f} pts [{lo:.1f}, {hi:.1f}] (dev, n={n}, adjusted p={p_adj:.3f}): uniform RRF is the wrong fusion for this workload because text channels outvote the one visual channel. Per-modality attribution therefore motivated a query-type router, whose claim is scoped to queries that name a visual (router recall by group: {scope_note}).",
            "FAIL": "Plain RRF did not underperform CLIP alone on pixel-only queries (paired 95% CI [{lo:.1f}, {hi:.1f}] pts, dev, n={n}); uniform RRF is retained.",
            "INCONCLUSIVE": "On pixel-only queries CLIP alone differed from plain RRF by {diff:+.1f} pts [{lo:.1f}, {hi:.1f}] (dev, n={n}); the data neither confirm nor rule out the pre-set effect, so uniform RRF is retained by default and the router is not adopted.",
            "UNTESTABLE": "H2b could not be tested: the keyword router fired on only {recall:.0%} of the visual-only image queries (pre-set floor {floor:.0%}), so the router is not adopted and uniform fusion is retained. Router recall by group: {scope_note}.",
        }),
    "H3": dict(
        title="The VLM binds chart labels to values far better than Tesseract",
        test="chart images, dev: binding_ok of vlm-structured vs tesseract (paired exact McNemar) and absolute binding rate",
        min_effect=0.70,
        bar="vlm-structured binding >= 70% on dev charts AND better than Tesseract with adjusted p < .05. FAIL if the Wilson upper bound is below 70%",
        sentences={
            "PASS": "On chart images the structured VLM bound {a_rate:.0f}% of labels to values (Wilson [{wlo:.0f}, {whi:.0f}], dev, n={n}) against {b_rate:.0f}% for Tesseract (adjusted p={p_adj:.3f}).{pop_note}",
            "FAIL": "The structured VLM bound only {a_rate:.0f}% of chart labels to values (Wilson upper bound {whi:.0f}% < 70%, dev, n={n}) against {b_rate:.0f}% for Tesseract; the VLM's cost is not justified for charts and chart-value questions remain a documented failure mode.{pop_note}",
            "INCONCLUSIVE": "The structured VLM bound {a_rate:.0f}% of chart labels (Wilson [{wlo:.0f}, {whi:.0f}], dev, n={n}) against {b_rate:.0f}% for Tesseract; the evidence does not settle whether it clears the 70% bar.{pop_note}",
        }),
    "H4": dict(
        title="The VLM's accuracy gain is worth its latency",
        test="overall binding_ok gain (vlm-structured minus tesseract) and mean per-image latency ratio, dev gradable queries",
        min_effect=0.30,
        bar="binding gain >= 30 pts AND latency ratio <= 40x (point estimates; the measured ratio is reported either way)",
        sentences={
            "PASS": "The structured VLM raised label-value binding by {gain:.0f} pts at {ratio:.0f}x Tesseract's per-image latency ({vlm_s:.1f}s vs {tess_s:.2f}s), inside the pre-set trade-off; charts and screenshots are routed to the VLM.",
            "FAIL": "The structured VLM raised label-value binding by {gain:.0f} pts at {ratio:.0f}x Tesseract's per-image latency ({vlm_s:.1f}s vs {tess_s:.2f}s), outside the pre-set trade-off (>= 30 pts at <= 40x); the routing decision is reported with the measured numbers and no adoption claim.",
            "INCONCLUSIVE": "The structured VLM raised label-value binding by {gain:.0f} pts at {ratio:.0f}x Tesseract's per-image latency ({vlm_s:.1f}s vs {tess_s:.2f}s).",
        }),
    "H5": dict(
        title="Guardrail operating point (descriptive; no pass/fail)",
        test="dev operating point chosen by minimum expected cost (hallucination 3x abstention): unanswerable abstention and false abstention with Wilson intervals",
        min_effect=0.0,
        bar="NONE BY DESIGN: with ~12 dev / ~8 test unanswerable queries a binary bar cannot be resolved (a Wilson lower bound above 70% needs 12/12). Reported as estimates with intervals; see H5p for the testable claim",
        sentences={
            "DESCRIPTIVE": "At the cost-chosen operating point (hallucination weighted {cost_h:.0f}x abstention) the gate abstained on {abs_unans:.0f}% of unanswerable queries (Wilson [{ulo:.0f}, {uhi:.0f}], n={n_un}) and wrongly refused {false_abs:.0f}% of answerable ones (Wilson [{flo:.0f}, {fhi:.0f}], n={n_ans}), dev; no pass/fail claim was registered for this point because the sample cannot resolve one.",
        }),
    "H5p": dict(
        title="The evidence gate discriminates answerable from unanswerable queries (AUC)",
        test="gate probability, answerable vs unanswerable, dev: AUC with bootstrap 95% CI",
        min_effect=0.80,
        bar="AUC >= 0.80 AND bootstrap lower bound >= 0.65 (PASS); upper bound < 0.80 (FAIL); otherwise INCONCLUSIVE. Not in the paired-test family",
        sentences={
            "PASS": "The evidence gate separated answerable from unanswerable queries with AUC {auc:.2f} [{lo:.2f}, {hi:.2f}] (dev, n_unanswerable={n_un}), clearing the pre-set 0.80 bar.",
            "FAIL": "The evidence gate's AUC was {auc:.2f} [{lo:.2f}, {hi:.2f}] (dev, n_unanswerable={n_un}); the interval rules out the pre-set 0.80 bar, so the guardrail is not adequate as built.",
            "INCONCLUSIVE": "The evidence gate's AUC was {auc:.2f} [{lo:.2f}, {hi:.2f}] (dev, n_unanswerable={n_un}); with so few unanswerable queries the interval is too wide to confirm or refute the 0.80 bar.",
        }),
    "H6": dict(
        title="The LLM judge is trustworthy",
        test="quadratic-weighted Cohen's kappa of judge vs your blind grades on the 60-row sheet, with its bootstrap 95% CI",
        min_effect=0.60,
        bar="PASS: the kappa CI lower bound >= 0.60. FAIL: the CI upper bound < 0.60. INCONCLUSIVE: the interval overlaps 0.60. The judge is ADOPTED as the primary metric only on PASS; on FAIL or INCONCLUSIVE human grades are primary. The rubric is NOT tightened and the judge NOT re-run. At n=60 the CI half-width is about 0.14, so a borderline judge is expected to be INCONCLUSIVE",
        sentences={
            "PASS": "The LLM judge reached quadratic-weighted kappa {kappa:.2f} [{klo:.2f}, {khi:.2f}] against blind human grades (n={n}); the interval lies above the pre-set 0.60 bar, so the judge is adopted as the primary accuracy metric.",
            "FAIL": "The LLM judge's quadratic-weighted kappa was {kappa:.2f} [{klo:.2f}, {khi:.2f}] (n={n}); the interval lies below the pre-set 0.60 bar, so the judge is rejected and human grades on the sheet are the primary accuracy metric.",
            "INCONCLUSIVE": "The LLM judge's quadratic-weighted kappa was {kappa:.2f} [{klo:.2f}, {khi:.2f}] (n={n}); the interval overlaps the pre-set 0.60 bar, so the judge is not adopted and human grades on the sheet remain the primary accuracy metric.",
        }),
}


# ------------------------------------------------------------------------------ verdict rules
def paired_verdict(a, b, min_effect: float) -> dict:
    """a, b: per-query booleans on the same queries; tests whether a exceeds b."""
    mc = mcnemar_exact(a, b)
    bs = paired_bootstrap(a, b)
    return {"n": mc["n"], "diff": 100 * mc["diff"], "lo": 100 * bs["lo"], "hi": 100 * bs["hi"], "p": mc["p"],
            "a_rate": 100 * sum(map(bool, a)) / max(len(a), 1), "b_rate": 100 * sum(map(bool, b)) / max(len(b), 1), "min_effect": 100 * min_effect}


def status_from_paired(v: dict, p_adj: float) -> str:
    if v["diff"] >= v["min_effect"] and v["lo"] > 0 and p_adj < ALPHA:
        return "PASS"
    if v["hi"] < v["min_effect"]:
        return "FAIL"
    return "INCONCLUSIVE"


# ------------------------------------------------------------------------------ artifact layout
FILES = {
    "fusion_dev": "fusion_dev/fusion_matrix.json",
    "fusion_pixel_dev": "fusion_pixel_dev/fusion_matrix.json",
    "vision": "vision/vision.json",
    "gate": "dev_real/gate_curve.json",
    "kappa": "kappa.json",
    "tuned": "fusion_tuned.json",
    "test_analysis": "test_real/analysis.json",
    "test_meta": "test_real/run_meta.json",
    "test_cost": "test_real/cost.json",
    "router_audit": "router_audit.json",
    "router_clf": "router_classifier_audit.json",
}


def _load(runs: Path, key: str):
    p = Path(runs) / FILES[key]
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _hits(fm: dict, config: str, group: str) -> tuple[list[bool], list[str]]:
    ids = sorted(q for q, g in fm["qgroup"].items() if g == group and q in fm["per_query"][config])
    return [fm["per_query"][config][q]["hit"] for q in ids], ids


def evaluate(runs: Path) -> dict:
    """Apply every pre-registered rule to the artifacts in ``runs``. Missing artifacts -> status NOT RUN (never a placeholder)."""
    out: dict[str, dict] = {}
    from documind.evaluation.power import mde

    fd, fp = _load(runs, "fusion_dev"), _load(runs, "fusion_pixel_dev")
    pending: dict[str, dict] = {}
    if fd and "per_query" in fd:
        da, _ = _hits(fd, "dense", "paraphrase_hard")
        ba, _ = _hits(fd, "bm25", "paraphrase_hard")
        if da:  # n = 0 -> the hypothesis is NOT RUN (never a crash, never a number)
            pending["H1"] = {**paired_verdict(da, ba, HYPOTHESES["H1"]["min_effect"])}
            singles = [c for c in fd["channels"] if c != "fused"]
            best = max(singles, key=lambda c: sum(_hits(fd, c, "paraphrase_hard")[0]))
            fa, _ = _hits(fd, "fused", "paraphrase_hard")
            bb, _ = _hits(fd, best, "paraphrase_hard")
            v = paired_verdict(fa, bb, HYPOTHESES["H2"]["min_effect"])
            lf, _ = _hits(fd, "fused", "lexical")
            lb, _ = _hits(fd, "bm25", "lexical")
            v.update(best=best, lex_diff=100 * (sum(lf) - sum(lb)) / max(len(lf), 1) if lf else 0.0, mde=100 * (mde(v["n"], 0.4) or 1.0))
            pending["H2"] = v
    if fp and "per_query" in fp and "clip" in fp["per_query"]:
        ca, _ = _hits(fp, "clip", "visual_only")
        fa2, _ = _hits(fp, "fused", "visual_only")
        if ca:
            pending["H2b"] = paired_verdict(ca, fa2, HYPOTHESES["H2b"]["min_effect"])
    vis = _load(runs, "vision")
    if vis and "per_query" in vis and "vlm-structured" in vis["per_query"] and "tesseract" in vis["per_query"]:
        ids = sorted(q for q, k in vis["kinds"].items() if k == "chart" and q in vis["per_query"]["vlm-structured"] and q in vis["per_query"]["tesseract"])
        va = [vis["per_query"]["vlm-structured"][q] for q in ids]
        ta = [vis["per_query"]["tesseract"][q] for q in ids]
        if ids:  # no chart queries -> H3 NOT RUN
            v = paired_verdict(va, ta, HYPOTHESES["H3"]["min_effect"])
            _, wlo, whi = wilson(sum(va), len(va))
            v.update(wlo=100 * wlo, whi=100 * whi)
            # the pooled chart set mixes populations (revenue charts / headcount charts / ledger charts): report each, flag heterogeneity
            pops = {}
            for q in ids:
                pops.setdefault(vis.get("groups", {}).get(q, "all"), []).append(vis["per_query"]["vlm-structured"][q])
            pi = {g: wilson(sum(x), len(x)) for g, x in pops.items()}
            v["by_population"] = {g: {"n": len(pops[g]), "rate": 100 * pi[g][0], "lo": 100 * pi[g][1], "hi": 100 * pi[g][2]} for g in pi}
            gs = list(pi)
            v["heterogeneous"] = any(pi[a][1] > pi[b][2] or pi[b][1] > pi[a][2] for i, a in enumerate(gs) for b in gs[i + 1:])
            v["pop_note"] = (" Binding differed across chart populations (" + "; ".join(f"{g} {x['rate']:.0f}%, n={x['n']}" for g, x in v["by_population"].items()) + "), so the pooled figure should not be read as one rate.") if v["heterogeneous"] else ""
            pending["H3"] = v
    clf = _load(runs, "router_clf")
    if "H2b" in pending:
        from documind.evaluation.router_audit import RECALL_FLOOR, router_floor

        pending["H2b"]["scope_note"] = ", ".join(f"{g} {c['recall']:.2f}" for g, c in sorted(clf["by_group"].items()) if c["image_queries"] >= 5) if clf else "not measured"
        pending["H2b"]["floor_info"] = router_floor(clf) if clf else None
    # Bonferroni over the FIXED family of 4: a verdict never changes when other hypotheses are evaluated later
    fam = [k for k in ("H1", "H2", "H2b", "H3") if k in pending]
    adj = {k: min(1.0, 4 * pending[k]["p"]) for k in fam}
    for k in fam:
        v = pending[k]
        v["p_adj"] = adj[k]
        if k == "H3":  # absolute bar, not a paired-difference bar
            v["status"] = ("PASS" if v["a_rate"] >= 70 and v["diff"] > 0 and adj[k] < ALPHA else "FAIL" if v["whi"] < 70 else "INCONCLUSIVE")
        else:
            v["status"] = status_from_paired(v, adj[k])
        if v["n"] < MIN_N_VERDICT:  # too few paired observations: the paired CI degenerates, so only INCONCLUSIVE is honest
            v["status"], v["n_small"] = "INCONCLUSIVE", True
        if k == "H2b" and v.get("floor_info") and not v["floor_info"]["ok"]:
            v["status"], v["recall"], v["floor"] = "UNTESTABLE", v["floor_info"]["recall"] or 0.0, v["floor_info"].get("floor", 0.5)
        out[k] = v
    if vis and "tesseract" in vis.get("backends", {}) and "vlm-structured" in vis.get("backends", {}):
        t, m = vis["backends"]["tesseract"], vis["backends"]["vlm-structured"]
        gain = 100 * (m["binding_ok"]["mean"] - t["binding_ok"]["mean"])
        ratio = m["latency_s"]["mean"] / max(t["latency_s"]["mean"], 1e-9)
        out["H4"] = {"gain": gain, "ratio": ratio, "vlm_s": m["latency_s"]["mean"], "tess_s": t["latency_s"]["mean"], "min_effect": 30.0,
                     "status": "PASS" if gain >= 30 and ratio <= 40 else "FAIL"}
    g = _load(runs, "gate")
    if g:
        op = g["operating_point"]
        k_u, n_u, k_f, n_f = op["unans_abstained"], op["n_unanswerable"], op["ans_abstained"], op["n_answerable"]
        pu, ulo, uhi = wilson(k_u, max(n_u, 1))
        pf, flo, fhi = wilson(k_f, max(n_f, 1))
        if n_u > 0 and n_f > 0:  # either rate undefined -> NOT RUN rather than "nan%"
            out["H5"] = {"abs_unans": 100 * pu, "ulo": 100 * ulo, "uhi": 100 * uhi, "false_abs": 100 * pf, "flo": 100 * flo, "fhi": 100 * fhi,
                         "n_un": n_u, "n_ans": n_f, "cost_h": COST_HALLUCINATION, "min_effect": 0.0, "status": "DESCRIPTIVE"}
        if "probs" in g and n_u > 0 and n_f > 0:
            from documind.evaluation.power import auc_ci

            pos = [p for p, a in zip(g["probs"], g["answerable"]) if a]
            neg = [p for p, a in zip(g["probs"], g["answerable"]) if not a]
            a_, lo_, hi_ = auc_ci(pos, neg)
            out["H5p"] = {"auc": a_, "lo": lo_, "hi": hi_, "n_un": len(neg), "n_ans": len(pos), "min_effect": 0.8,
                          "status": "PASS" if a_ >= 0.80 and lo_ >= 0.65 else "FAIL" if hi_ < 0.80 else "INCONCLUSIVE"}
            if min(len(pos), len(neg)) < MIN_N_VERDICT:
                out["H5p"].update(status="INCONCLUSIVE", n_small=True)
    kp = _load(runs, "kappa")
    if kp and kp.get("n") and not any(x != x for x in kp["judge_answer_kappa_quadratic"]["ci"]):  # n = 0 or an undefined CI -> NOT RUN
        k = kp["judge_answer_kappa_quadratic"]
        out["H6"] = {"kappa": k["kappa"], "klo": k["ci"][0], "khi": k["ci"][1], "n": kp["n"], "min_effect": 0.6,
                     "status": "PASS" if k["ci"][0] >= 0.60 else "FAIL" if k["ci"][1] < 0.60 else "INCONCLUSIVE"}
        if kp["n"] < MIN_N_VERDICT:
            out["H6"].update(status="INCONCLUSIVE", n_small=True)
    return out


def sentence_for(h: str, verdict: dict) -> str:
    t = HYPOTHESES[h]["sentences"][verdict["status"]]
    return t.format(**{**{"min_effect": verdict.get("min_effect", 0)}, **verdict})


# ------------------------------------------------------------------------------ rendering
CAVEAT = ("Metrics are on a synthetic corpus whose queries and router lexicon were written by the same author; under lexicon perturbation the router "
          "classifier's F1 ranged [{f1_lo:.2f}, {f1_hi:.2f}] (random same-size lexicons averaged {null_f1:.2f}).")


def clause_block() -> str:
    """Every permitted sentence, in a fixed order. Rendered into the pre-registration AND checked against the sealed document by `report build`,
    so a sentence edited in code after the seal is detected."""
    out = []
    for h, spec in HYPOTHESES.items():
        for status, sent in spec["sentences"].items():
            if sent:
                out.append(f"[{h}/{status}] {sent}")
    out.append(f"[CAVEAT] {CAVEAT}")
    return "\n".join(out)


def render_prereg(split_info: dict, power_rows: list[dict], allowances: dict | None = None, extra: str = "") -> str:
    allowances = allowances or {}
    md = ["# Phase 3/4 pre-registration", "",
          "Written and sealed BEFORE any real-model result exists. Rendered from `documind/evaluation/prereg.py`, the same code that issues verdicts.", "",
          f"- split: `{split_info['split_hash'][:16]}...` (seed {split_info['seed']}, dev {split_info['counts']['dev']} / test {split_info['counts']['test']})",
          f"- benchmark files: " + ", ".join(f"`{k}` `{v[:12]}...`" for k, v in split_info["benchmark_files"].items()),
          f"- cost ratio for the guardrail: hallucination = {COST_HALLUCINATION:g}x abstention. Visual-intent lexicon (router): {', '.join(VISUAL_LEXICON)}",
          "- ALL tuning (fusion weights, router weights, gate threshold, routing rule) uses the dev split only. The test split is run ONCE (`eval run --split test`, full).",
          "- The canary (`canary/`) is a separate fixed set outside the benchmark; it never touches dev or test.",
          "- A second full test run, a post-seal edit to this file, the benchmark, the split or the sealed sentences voids the pre-registration; `report build` refuses (or labels EXPLORATORY with `--exploratory`).", "",
          "## Verdict rules", "",
          "PASS = observed effect >= minimum AND paired 95% CI excludes 0 AND adjusted p < .05, where adjusted p = min(1, 4p) (Bonferroni over the FIXED family H1, H2, H2b, H3; chosen over Holm because decisions are sequential and a verdict must not change when later results arrive). "
          "FAIL = the paired CI upper bound is below the minimum effect (effect ruled out). INCONCLUSIVE = neither. DESCRIPTIVE = reported with intervals, no test registered. "
          "Absence of significance is never reported as absence of effect.", "", "## Hypotheses", ""]
    for h, sp in HYPOTHESES.items():
        md += [f"### {h}: {sp['title']}", f"- test: {sp['test']}", f"- bar: {sp['bar']}", ""]
    md += ["## Power (what n can decide; computed BEFORE the seal)", "",
           "`powered` = at least 80% power at the PLANNING effect, which is an assumption fixed here, before real data. Paired rows assume discordance d=0.4.", "",
           "| id | n | test | pre-set min effect | power at min | planning effect (assumed) | power at planning | powered | allowance |", "|---|---|---|---|---|---|---|---|---|"]
    f = lambda x: "-" if x is None else f"{100 * x:.0f}%"
    for r in power_rows:
        md.append(f"| {r['id']} | {r['n']} | {r['test']} | {r['min_effect'] if r['min_effect'] is not None else '-'} | {f(r['power_at_min'])} | {r['planning_effect'] if r['planning_effect'] is not None else '-'} | {f(r['power_at_planning'])} | {'yes' if r['powered'] else '**NO**'} | {allowances.get(r['id'], '')} |")
    md += [""] + [f"- {r['id']}: {r['note']}" for r in power_rows if r.get("note")]
    md += ["", "**Consequences registered in advance.** (1) Underpowered hypotheses are listed above with the reason they were allowed; their expected outcome is INCONCLUSIVE and a significant result at that n likely overstates the effect (winner's curse). "
           "(2) Templated queries from the same family/system are not independent; McNemar p-values are somewhat optimistic. (3) The test split (~40% of n) cannot confirm small effects; test results are descriptive, with intervals.",
           "", "## Permitted sentences (sealed verbatim)", "", "```", clause_block(), "```", "", extra]
    return "\n".join(md) + "\n"
