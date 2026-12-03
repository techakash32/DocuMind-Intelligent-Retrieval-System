"""LLM-as-judge with a human calibration loop.

A judge is only a measuring instrument once its agreement with a human is measured. Workflow:
  1. sample_for_human   -> blind CSV (no judge/rule labels shown) + a separate key file
  2. you grade the CSV (correct / partial / wrong, and citations supported / unsupported / none)
  3. run_judge on the same sample
  4. calibrate          -> Cohen's kappa (unweighted + quadratic), confusion matrices, disagreement lists
Only if kappa clears your bar (suggested: quadratic-weighted >= 0.6) should the judge become the primary metric.
Caveat: if the judge model is also the answering model (qwen2.5:7b here) it can favour its own style;
use a different model for the judge if you have one.
"""
from __future__ import annotations

import csv
import json
import random
import re
from pathlib import Path

from documind.evaluation.metrics import citation_metrics, score_answer
from documind.evaluation.stats import cohens_kappa

ANSWER_LABELS = ["wrong", "partial", "correct"]
CITE_LABELS = ["none", "unsupported", "supported"]

RUBRIC = """You are a strict grader. Grade the CANDIDATE answer against the REFERENCE, using only the information given.

ANSWER grade:
- correct: every required fact in the reference is stated, and nothing in the candidate contradicts the reference.
- partial: at least one required fact is stated but another is missing, OR all required facts are stated but the candidate also asserts a conflicting value as if it were the answer.
- wrong: no required fact is stated, a required fact is contradicted, or the candidate declines to answer.
Ignore style, length and extra harmless detail. Do not use outside knowledge. Arithmetic results count as correct only if they equal the reference.

CITATIONS grade (look only at the CITED PASSAGES):
- none: the candidate cites nothing.
- supported: the cited passages contain the information the candidate's key claims rely on.
- unsupported: citations exist but the passages do not contain that information (or contain a conflicting value).

Reply with JSON only: {"answer": "correct|partial|wrong", "citations": "none|unsupported|supported", "reason": "<= 20 words"}"""


def render_reference(spec: dict | None) -> str:
    if not spec:
        return "(no reference; the question should be declined)"
    if spec["kind"] == "groups":
        facts = " AND ".join("(" + " OR ".join(g) + ")" for g in spec["groups"])
        extra = f" The answer must NOT present {', '.join(spec['forbid'])} as the answer." if spec.get("forbid") else ""
        return f"Required facts, all of which must be present: {facts}.{extra}"
    if spec["kind"] == "ambiguous":
        return "The question is ambiguous. A correct answer gives the value for EACH candidate, named, or asks which is meant: " + "; ".join(
            f"{c['name']} = " + "/".join(g[0] for g in c["groups"]) for c in spec["candidates"])
    return json.dumps(spec)


def rule_labels(rec: dict, q, res=None, by_id=None) -> dict:
    sc = score_answer(rec["answer"], q.answer)
    ans = "correct" if sc["correct"] else "partial" if sc["matched"] > 0 and not sc.get("picked_forbidden", False) and sc["matched"] < sc["total"] else "wrong"
    cit = "none"
    if rec["citations"]:
        if res is not None and by_id is not None:
            cited = [by_id[i] for i in rec["citations"] if i in by_id]
            cit = "supported" if citation_metrics(cited, q.evidence, res)["correct"] else "unsupported"
        else:
            cit = "unsupported"
    return {"answer": ans, "citations": cit}


def _parse(raw: str) -> dict | None:
    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    if d.get("answer") in ANSWER_LABELS and d.get("citations") in CITE_LABELS:
        return {"answer": d["answer"], "citations": d["citations"], "reason": str(d.get("reason", ""))[:200]}
    return None


class Judge:
    def __init__(self, client, model: str, num_ctx: int = 8192):
        self.client, self.model, self.num_ctx = client, model, num_ctx
        self.name = f"judge:{model}"

    def grade(self, question: str, spec: dict | None, answer: str, cited_texts: dict) -> dict:
        passages = "\n\n".join(f"[{i}] {t}" for i, t in enumerate(cited_texts.values(), 1)) or "(none)"
        user = f"QUESTION: {question}\n\nREFERENCE: {render_reference(spec)}\n\nCANDIDATE: {answer}\n\nCITED PASSAGES:\n{passages}"
        for _ in range(2):  # one retry on malformed JSON
            raw = self.client.chat(self.model, [{"role": "system", "content": RUBRIC}, {"role": "user", "content": user}],
                                   temperature=0.0, json_mode=True, num_ctx=self.num_ctx)
            d = _parse(raw)
            if d:
                return d
        return {"answer": "wrong", "citations": "none", "reason": "judge output unparseable", "error": True}


# ------------------------------------------------------------------------------ sampling
# DECISION (made before grading, recorded in the manifest and in PHASE5.md): the 60-row sheet is STRATIFIED by query type with EQUAL allocation (round-robin over
# the types that have answered responses; a type with fewer rows gives all it has and the remainder goes to the others). A plain random sample of ~9 types x 60
# rows leaves some types with 0-2 graded rows; equal allocation guarantees every gradeable type is represented.
# Consequences stated up front: (1) the pooled kappa is over a design-weighted sample (small types are over-represented relative to the population);
# (2) per-type kappa is UNDERPOWERED at about n/T rows per type and is therefore NOT reported: only exact agreement with a Wilson interval per type is.
SAMPLING_METHOD = "stratified by query type, equal allocation (round-robin), seeded shuffle of row order; opaque row ids"


def answered_pool(records: list[dict]) -> dict[str, list[dict]]:
    by_type: dict[str, list] = {}
    for r in records:
        if r["stage"] == "full" and not r["abstained"] and r["answer"]:
            by_type.setdefault(r["type"], []).append(r)
    return by_type


def sample_for_human(records: list[dict], queries: list, n: int = 60, seed: int = 0) -> tuple[list[dict], list[dict]]:
    """Stratified (by query type, equal allocation) sample of ANSWERED responses. Returns (blind_rows, key_rows).
    The blind rows carry an opaque ``row_id`` (r001...) and NO qid, type, model name, retrieval score or channel: qids are sequential by type (q0001-q0020 are one
    type) and `h...` marks the hard split, so they would hand the grader information the grade should not depend on. The key maps row_id -> qid/type."""
    qmap = {q.qid: q for q in queries}
    by_type = answered_pool(records)
    pool = sum(len(v) for v in by_type.values())
    rng = random.Random(seed)
    chosen: list[dict] = []
    types = sorted(by_type)
    for t in types:
        by_type[t] = sorted(by_type[t], key=lambda r: r["qid"])  # a canonical order, so the seed alone determines the sample
        rng.shuffle(by_type[t])
    i = 0
    while len(chosen) < min(n, pool):  # round-robin across types
        t = types[i % len(types)]
        if by_type[t]:
            chosen.append(by_type[t].pop())
        i += 1
        if i > 10 * (n + len(types)):
            break
    rng.shuffle(chosen)
    blind, key = [], []
    for j, r in enumerate(chosen, 1):
        q = qmap[r["qid"]]
        rid = f"r{j:03d}"
        blind.append({"row_id": rid, "question": r["question"], "reference": render_reference(q.answer), "answer": r["answer"],
                      "cited_passages": " || ".join(r.get("cited_texts", {}).values()) or "(none)", "human_answer": "", "human_citations": ""})
        key.append({"row_id": rid, "qid": r["qid"], "type": r["type"]})
    return blind, key


FROZEN_COLUMNS = ("row_id", "question", "reference", "answer", "cited_passages")


def sheet_digest(rows: list[dict]) -> str:
    """Hash of everything except the human's columns, in order: detects rows deleted, edited or re-ordered after export."""
    import hashlib

    return hashlib.sha256(json.dumps([[r[c] for c in FROZEN_COLUMNS] for r in rows], ensure_ascii=False).encode("utf-8")).hexdigest()


def sheet_manifest(blind: list[dict], key: list[dict], records: list[dict], queries: list, n: int, seed: int) -> dict:
    pool = {t: len(v) for t, v in sorted(answered_pool(records).items())}
    chosen: dict[str, int] = {}
    for k in key:
        chosen[k["type"]] = chosen.get(k["type"], 0) + 1
    all_types = sorted({q.type for q in queries if q.answerable})
    uncovered = [t for t in all_types if chosen.get(t, 0) == 0]
    return {"method": SAMPLING_METHOD, "n_requested": n, "n": len(blind), "seed": seed, "pool_answered_by_type": pool, "chosen_by_type": dict(sorted(chosen.items())),
            "min_per_type": min(chosen.values()) if chosen else 0, "max_per_type": max(chosen.values()) if chosen else 0,
            "answerable_types_with_zero_graded_rows": uncovered, "sheet_sha256": sheet_digest(blind),
            "columns_shown_to_grader": [c for c in blind[0]] if blind else [],
            "note": "pooled kappa is over this stratified design; per-type kappa is underpowered and not reported (exact agreement per type is)"}


def write_sheet(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def read_sheet(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------------------- calibration
def calibrate(human: list[dict], judge: dict[str, dict], rule: dict[str, dict], qtype: dict[str, str] | None = None) -> dict:
    ungraded = [h["qid"] for h in human if h["human_answer"].strip().lower() not in ANSWER_LABELS]
    if ungraded:  # silently dropping rows would shrink n and bias kappa; refuse instead
        raise ValueError(f"{len(ungraded)} of {len(human)} rows are not graded (human_answer must be one of {ANSWER_LABELS}): {', '.join(ungraded[:8])}{' ...' if len(ungraded) > 8 else ''}")
    missing = [h["qid"] for h in human if h["qid"] not in judge]
    if missing:
        raise ValueError(f"the judge has not graded {len(missing)} sheet rows (run judge-run on the same sheet): {', '.join(missing[:8])}")
    ids = [h["qid"] for h in human]
    H = {h["qid"]: h for h in human}
    out = {"n": len(ids)}
    hv = [H[i]["human_answer"].strip().lower() for i in ids]
    for name, src in (("judge", judge), ("rule", rule)):
        sv = [src[i]["answer"] for i in ids]
        out[f"{name}_answer_kappa"] = cohens_kappa(hv, sv, ANSWER_LABELS)
        out[f"{name}_answer_kappa_quadratic"] = cohens_kappa(hv, sv, ANSWER_LABELS, "quadratic")
        out[f"{name}_disagreements"] = [{"qid": i, "human": h, "system": s} for i, h, s in zip(ids, hv, sv) if h != s]
    if qtype:  # per-type EXACT AGREEMENT with a Wilson interval; per-type kappa is deliberately not computed (n per type is far too small)
        from documind.evaluation.stats import wilson

        bt: dict[str, dict] = {}
        for i, h in zip(ids, hv):
            d = bt.setdefault(qtype.get(i, "?"), {"n": 0, "agree": 0})
            d["n"] += 1
            d["agree"] += int(h == judge[i]["answer"])
        for t, d in bt.items():
            pa, lo, hi = wilson(d["agree"], d["n"])
            d.update(agreement=pa, lo=lo, hi=hi)
        out["by_type"] = dict(sorted(bt.items()))
        out["n_by_type"] = {t: d["n"] for t, d in sorted(bt.items())}
    pos = {l: n for n, l in enumerate(ANSWER_LABELS)}
    worst = sorted(((abs(pos[h] - pos[judge[i]["answer"]]), i, h, judge[i]["answer"]) for i, h in zip(ids, hv) if h != judge[i]["answer"]), reverse=True)[:10]
    out["judge_worst"] = [{"qid": i, "human": h, "judge": j, "distance": d, "question": H[i].get("question", ""), "answer": H[i].get("answer", "")[:160],
                           "reason": judge[i].get("reason", "")} for d, i, h, j in worst]
    cids = [i for i in ids if H[i]["human_citations"].strip().lower() in CITE_LABELS]
    if cids:
        hc = [H[i]["human_citations"].strip().lower() for i in cids]
        for name, src in (("judge", judge), ("rule", rule)):
            out[f"{name}_citation_kappa"] = cohens_kappa(hc, [src[i]["citations"] for i in cids], CITE_LABELS)
    return out


def calibration_markdown(C: dict, judge_model: str, bar: float = 0.6) -> str:
    f = lambda k: f"{k['kappa']:.2f} [{k['ci'][0]:.2f}, {k['ci'][1]:.2f}]"
    md = ["# Judge calibration", "", f"Judge: `{judge_model}`. Human-graded sample: n={C['n']}. Cohen's kappa with bootstrap 95% CI.", "",
          "| grader vs human | kappa (unweighted) | kappa (quadratic-weighted) | exact agreement | disagreements |", "|---|---|---|---|---|"]
    for name in ("judge", "rule"):
        k = C[f"{name}_answer_kappa"]
        md.append(f"| {name} (answer) | {f(k)} | {f(C[f'{name}_answer_kappa_quadratic'])} | {100 * k['agreement']:.0f}% | {len(C[f'{name}_disagreements'])} |")
    for name in ("judge", "rule"):
        if f"{name}_citation_kappa" in C:
            k = C[f"{name}_citation_kappa"]
            md.append(f"| {name} (citations) | {f(k)} | - | {100 * k['agreement']:.0f}% | - |")
    jk = C["judge_answer_kappa_quadratic"]
    jq, (jlo, jhi) = jk["kappa"], jk["ci"]
    verdict = ("PASS: the interval lies above the bar; the judge is adopted." if jlo >= bar else "FAIL: the interval lies below the bar; the judge is rejected." if jhi < bar
               else "INCONCLUSIVE: the interval overlaps the bar; the judge is NOT adopted and your human grades remain the primary metric (expected at this n for an adequate judge; see the power table).")
    md += ["", f"**Decision rule (the pre-registered H6 rule, by confidence interval): PASS if the lower bound of quadratic-weighted kappa >= {bar}, FAIL if the upper bound < {bar}, else INCONCLUSIVE.** "
           f"Observed {jq:.2f} [{jlo:.2f}, {jhi:.2f}]: {verdict}", ""]
    if C.get("by_type"):
        md += ["## Judge vs human by query type (exact agreement, Wilson 95%)", "",
               "Per-type kappa is NOT reported: at this n per type it is uninterpretable (underpowered by design). The pooled kappa above is over a sheet stratified by type with equal "
               "allocation, so small types are over-represented relative to the benchmark.", "", "| type | n | agree | exact agreement [95% CI] |", "|---|---|---|---|"]
        md += [f"| {t} | {d['n']} | {d['agree']} | {100 * d['agreement']:.0f}% [{100 * d['lo']:.0f}-{100 * d['hi']:.0f}] |" for t, d in C["by_type"].items()]
        md += [""]
    md += ["## Confusion matrix, judge (rows = human, cols = judge)", "", "| human \\ judge | " + " | ".join(ANSWER_LABELS) + " |", "|---|---|---|---|"]
    for lab, row in zip(ANSWER_LABELS, C["judge_answer_kappa"]["confusion"]):
        md.append(f"| {lab} | " + " | ".join(map(str, row)) + " |")
    md += ["", "## The 10 worst judge-vs-human disagreements (largest ordinal distance first)", ""]
    md += [f"- `{w['qid']}` human **{w['human']}** vs judge **{w['judge']}**: {w['question']}  \n  answer: {w['answer']}  \n  judge reason: {w['reason']}" for w in C.get("judge_worst", [])] or ["(none: the judge agreed with you on every row)"]
    md += ["", "## Rule-based grader disagreements with the human", ""]
    md += [f"- `{d['qid']}`: human={d['human']}, rule={d['system']}" for d in C["rule_disagreements"]] or ["(none)"]
    md += ["", "## Rubric", "", "```", RUBRIC, "```"]
    return "\n".join(md) + "\n"
