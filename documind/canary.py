"""Canary: the first-contact check between this code and REAL models, run before the expensive dev run.

Every invariant a silent failure could violate gets a check with a remediation message. Components are injected, so each check is tested
with a deliberately broken fake (a BGR-flipping CLIP, a fence-wrapping VLM, ...). The canary uses its OWN fixed corpus and queries, written
under `canary/`; it never reads bench/, never touches dev/test, and never writes the test ledger.
"""
from __future__ import annotations

import json
import math
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from documind.evaluation.synth import _render_chart
from documind.retrieval.fusion import minmax_fusion, rrf

LIMITS = {"embed_s": 60.0, "vlm_per_image_s": 60.0, "llm_per_query_s": 120.0}
CANARY_FACT = "The canary service restarts every 7 hours."
CANARY_QUERIES = [
    {"id": "c1_text", "question": "How often does the canary service restart?", "expect": ["7"], "kind": "text"},
    {"id": "c2_image", "question": "What number is printed in the canary stamp image?", "expect": ["42"], "kind": "image"},
    {"id": "c3_chart", "question": "Which region is highest in the canary chart?", "expect": ["EMEA"], "kind": "chart"},
    {"id": "c4_unanswerable", "question": "What is the canary refund policy?", "expect": None, "kind": "unanswerable"},
    {"id": "c5_citation", "question": "How often does the canary service restart?", "expect": ["7"], "kind": "citation"},
]


# Every canary check has a runbook entry (tests enforce it): what to do, and what NOT to do. Printed by `documind canary` on failure; PHASE5.md carries the same text.
RUNBOOK = {
    "text_embedder_dim": "Do: revert the model or rebuild the index so dims/embedder match. Don't: pad/truncate vectors to make it fit.",
    "clip_unit_norm_and_dim": "Do: fix CLIP preprocessing (RGB, 224px, normalise) or the tower pairing. Don't: re-normalise outputs downstream to hide it.",
    "clip_color_binding": "Do: check channel order (BGR vs RGB) and the image/text tower pairing. Don't: skip the check because 2/3 colours matched once.",
    "fusion_total_order": "Do: fix the constant-score / empty-channel edge case in fusion.py. Don't: add epsilon noise to scores.",
    "vlm_json_extraction": "Do: strip markdown fences / prose in parse_vision_json, raise the token limit, or change the VLM prompt. Don't: lower the canary's expected value ('42'). "
                           "A VLM prompt or parser change is only allowed BEFORE `bench seal` (the seal hashes both); after it, you must re-seal while the test set is untouched.",
    "llm_citation_format": "Do: tighten the answerer prompt or switch the answering model. Don't: relax the [n] regex. Prompt edits are allowed only BEFORE `bench seal`.",
    "judge_labels": "Do: use a model that follows the JSON rubric (or fix the rubric) BEFORE `bench seal`; the rubric hash is sealed. Don't: edit the rubric after you have seen judge output on the test sample.",
    "stage_timing": "Do: `ollama ps`, warm the model (run the canary twice), close other GPU users. Don't: raise LIMITS to make it pass; a cold model hides in the dev run as a 4x slowdown.",
    "report_build_smoke": "Do: read canary/smoke/PORTFOLIO_SMOKE.md and the failing message, fix the writer or the report builder (a real trace carried something the stand-ins never did). Don't: patch the canary's expectations.",
    "clip": "Informational: no CLIP was configured, so the pixel-channel checks were skipped. The REAL canary must run with `--embedders real`.",
    "determinism_repeat": "Informational: an identical repeat is not guaranteed on a GPU. If answers differ a lot at temperature 0, the seed or sampling options are not reaching Ollama.",
    "canary_queries_info": "Informational: queries that did not behave as expected are retrieval/VLM quality signals, not canary failures.",
}


@dataclass
class CheckResult:
    name: str
    ok: bool
    message: str = ""
    seconds: float = 0.0
    soft: bool = False  # soft checks are reported but never fail the canary
    detail: dict = field(default_factory=dict)


def _timed(name, fn, timer=time.perf_counter, soft=False) -> CheckResult:
    t0 = timer()
    try:
        r = fn()
    except Exception as exc:  # noqa: BLE001 - an exception IS a canary failure, with the reason attached
        r = CheckResult(name, False, f"{type(exc).__name__}: {exc}")
    r.seconds = timer() - t0
    r.soft = soft or r.soft
    return r


# ---------------------------------------------------------------------------------------------- corpus
def make_canary_corpus(root: Path) -> Path:
    corpus = root / "corpus"
    (corpus / "figures").mkdir(parents=True, exist_ok=True)
    _render_chart(corpus / "figures" / "canary_chart.png", "Canary Revenue by Region", {"NA": 4.0, "EMEA": 9.0, "APAC": 6.0}, desc="bar chart")
    img = Image.new("RGB", (480, 200), "white")
    from PIL import ImageDraw

    from documind.evaluation.synth import _font

    ImageDraw.Draw(img).text((40, 60), "CANARY 42", fill="black", font=_font(64))
    img.save(corpus / "figures" / "canary_stamp.png")
    (corpus / "canary.md").write_text(
        "# Canary Service\n\n## Operations\n\n" + CANARY_FACT + "\n\n## Figures\n\n![Canary stamp image](figures/canary_stamp.png)\n\n![Canary revenue chart](figures/canary_chart.png)\n", encoding="utf-8")
    for name in ("red", "green", "blue"):
        Image.new("RGB", (224, 224), name).save(root / f"canary_{name}.png")
    return corpus


# ----------------------------------------------------------------------------------------------- checks
def check_text_dim(embedder, index=None) -> CheckResult:
    v = np.asarray(embedder.encode(["canary text"]))
    dim = int(v.shape[1])
    declared = getattr(embedder, "dim", None)
    if declared is not None and int(declared) != dim:
        return CheckResult("text_embedder_dim", False, f"embedder declares dim={declared} but produces {dim}: set dim or revert the model")
    if index is not None:
        idim = int(index.text_vecs.shape[1])
        if idim != dim:
            return CheckResult("text_embedder_dim", False, f"index was built with dim {idim} (embedder '{index.meta.get('text_embedder')}') but the current model '{getattr(embedder, 'name', '?')}' produces {dim}: rebuild the index or revert the model")
        if index.meta.get("text_embedder") not in (None, getattr(embedder, "name", None)):
            return CheckResult("text_embedder_dim", False, f"index embedder '{index.meta.get('text_embedder')}' != current '{getattr(embedder, 'name', None)}' (same dim, different space): rebuild the index")
    if not np.isfinite(v).all():
        return CheckResult("text_embedder_dim", False, "text embeddings contain NaN/inf")
    return CheckResult("text_embedder_dim", True, f"dim {dim}", detail={"dim": dim})


def check_clip(clip, workdir: Path, tol: float = 1e-3) -> list[CheckResult]:
    if clip is None:
        return [CheckResult("clip", True, "no CLIP configured", soft=True)]
    out = []
    paths = [str(workdir / f"canary_{c}.png") for c in ("red", "green", "blue")]
    ti = np.asarray(clip.encode_text([f"a solid {c} square" for c in ("red", "green", "blue")]))
    ii = np.asarray(clip.encode_images(paths))
    norms = np.concatenate([np.linalg.norm(ti, axis=1), np.linalg.norm(ii, axis=1)])
    bad = float(np.abs(norms - 1).max())
    out.append(CheckResult("clip_unit_norm_and_dim", bool(ti.shape[1] == ii.shape[1] and bad <= tol and np.isfinite(norms).all()),
                           "" if (ti.shape[1] == ii.shape[1] and bad <= tol) else f"CLIP output not unit-norm (max deviation {bad:.3g}) or text/image dims differ ({ti.shape[1]} vs {ii.shape[1]}): check preprocessing (RGB, 224px, normalisation)",
                           detail={"max_norm_deviation": bad, "dim": int(ii.shape[1])}))
    if ti.shape[1] != ii.shape[1]:
        return out  # the colour check is meaningless (and cannot run) when the two towers disagree on dimension
    pred = (ii @ ti.T).argmax(1)
    names = ["red", "green", "blue"]
    correct = int((pred == np.arange(3)).sum())
    ok = correct >= 2
    out.append(CheckResult("clip_color_binding", ok, "" if ok else "CLIP matched solid-colour squares to the wrong colour words ("
                           + ", ".join(f"{n}->{names[p]}" for n, p in zip(names, pred)) + "): a channel-order flip (BGR instead of RGB) is the usual cause; check preprocessing",
                           detail={"correct_of_3": correct}))
    return out


def check_fusion(rrf_fn=rrf, minmax_fn=minmax_fusion) -> CheckResult:
    cases = {"empty": {"a": [], "b": []}, "single": {"a": [3]}, "ties": {"a": [1, 2, 3], "b": [3, 2, 1]}, "disjoint": {"a": [1, 2], "b": [3, 4]}}
    scored = {"constant": {"a": [(1, 0.5), (2, 0.5), (3, 0.5)]}, "zeros": {"a": [(1, 0.0), (2, 0.0)], "b": [(2, 0.0)]}, "single": {"a": [(7, 1.0)]}, "empty": {"a": []}}
    for name, rk in cases.items():
        for weights in (None, {"a": 0.0}, {"a": 2.0, "b": 0.5}):
            r1, r2 = rrf_fn(rk, 60, weights), rrf_fn(rk, 60, weights)
            sc = [x for _, x in r1]
            if r1 != r2 or not all(math.isfinite(x) for x in sc) or len({i for i, _ in r1}) != len(r1) or any(sc[i] < sc[i + 1] for i in range(len(sc) - 1)):
                return CheckResult("fusion_total_order", False, f"RRF produced a non-finite, non-deterministic or unordered result on case '{name}' (weights {weights}): check k and weights")
    for name, sl in scored.items():
        r = minmax_fn(sl, None)
        if not all(math.isfinite(x) for _, x in r) or r != minmax_fn(sl, None):
            return CheckResult("fusion_total_order", False, f"min-max fusion produced NaN/inf or unstable output on case '{name}': a constant-score channel divides by zero; check the min/max bounds")
    return CheckResult("fusion_total_order", True)


def check_vlm_json(vision, image_path: Path, expect_text: str = "42", retries: int = 3) -> CheckResult:
    last = None
    for attempt in range(1, retries + 1):
        r = vision.describe(str(image_path))
        last = r
        if getattr(r, "parsed", True) and (r.ocr_text or r.caption):
            if expect_text and expect_text not in (r.ocr_text + " " + r.caption):
                return CheckResult("vlm_json_extraction", False, f"VLM returned valid output but it does not contain the printed value '{expect_text}' (got {r.ocr_text[:80]!r}): image preprocessing, resolution or model capability",
                                   detail={"attempts": attempt})
            return CheckResult("vlm_json_extraction", True, f"parsed on attempt {attempt}", detail={"attempts": attempt, "latency_s": getattr(r, "latency_s", 0.0), "tokens": getattr(r, "tokens", 0)})
    head = (last.caption if last else "")[:120].replace("\n", "\\n")
    return CheckResult("vlm_json_extraction", False, f"VLM JSON did not parse in {retries} attempts: got {head!r}. If it is wrapped in markdown fences or prose, change the prompt or strip them; if truncated, raise the token limit")


def check_llm_citation(answer_fn) -> CheckResult:
    """answer_fn() -> (answer_text, n_context_items)"""
    ans, n_ctx = answer_fn()
    nums = [int(x) for m in re.finditer(r"\[(\d+(?:\s*,\s*\d+)*)\]", ans) for x in re.split(r"\s*,\s*", m.group(1))]
    if not nums:
        return CheckResult("llm_citation_format", False, f"citation format drift: expected [n] markers, got none in {ans[:100]!r}")
    if any(n < 1 or n > n_ctx for n in nums):
        return CheckResult("llm_citation_format", False, f"dangling citation numbers {nums} for {n_ctx} context items")
    return CheckResult("llm_citation_format", True, f"cited {nums}")


def check_judge(judge) -> CheckResult:
    from documind.evaluation.judge import ANSWER_LABELS, CITE_LABELS

    r = judge.grade("How often does the canary service restart?", {"kind": "groups", "groups": [["7"]]}, "Every 7 hours [1].", {"c": CANARY_FACT})
    if r.get("error") or r["answer"] not in ANSWER_LABELS or r["citations"] not in CITE_LABELS:
        return CheckResult("judge_labels", False, f"judge output unusable ({r}): the judge model is not following the JSON rubric (labels must be one of {ANSWER_LABELS} / {CITE_LABELS})")
    bad = judge.grade("How often does the canary service restart?", {"kind": "groups", "groups": [["7"]]}, "Every 90 days.", {})
    note = "" if (r["answer"] == "correct" and bad["answer"] == "wrong") else f" (sanity: correct answer graded '{r['answer']}', wrong answer graded '{bad['answer']}')"
    return CheckResult("judge_labels", True, "labels valid" + note, detail={"sanity_ok": r["answer"] == "correct" and bad["answer"] == "wrong"})


def check_timing(timings: dict, limits: dict | None = None) -> CheckResult:
    lim = {**LIMITS, **(limits or {})}
    msgs = {"embed_s": "embedding > {l:.0f}s: running on a very slow device?", "vlm_per_image_s": "VLM > {l:.0f}s/image: the model may not be resident (cold load or CPU fallback); run `ollama ps`",
            "llm_per_query_s": "LLM > {l:.0f}s/query: model not resident or too large for this machine; run `ollama ps`"}
    for k, l in lim.items():
        if timings.get(k, 0) > l:
            return CheckResult("stage_timing", False, msgs[k].format(l=l) + f" (measured {timings[k]:.1f}s)", detail=timings)
    return CheckResult("stage_timing", True, detail=timings)


# --------------------------------------------------------------------------------------------- runner
def run_canary(text_embedder, clip_embedder, vision, answer_factory, judge, root: Path, index=None, timer=time.perf_counter, limits=None, models: dict | None = None) -> dict:
    """answer_factory(corpus) -> ask(question, permissive=False) -> (answer, n_ctx, abstained). The citation-format check asks with a permissive gate so it
    cannot be masked by abstention; the informational queries use the normal gate. Returns the report dict (also written to root)."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    corpus = make_canary_corpus(root)
    results: list[CheckResult] = []
    timings: dict[str, float] = {}

    t0 = timer()
    results.append(_timed("text_embedder_dim", lambda: check_text_dim(text_embedder, index), timer))
    timings["embed_s"] = timer() - t0
    results += check_clip(clip_embedder, root)
    results.append(_timed("fusion_total_order", check_fusion, timer))
    if vision is not None and getattr(vision, "name", "none") != "none":
        r = _timed("vlm_json_extraction", lambda: check_vlm_json(vision, corpus / "figures" / "canary_stamp.png"), timer)
        timings["vlm_per_image_s"] = r.seconds / max(r.detail.get("attempts", 1), 1)
        results.append(r)
    if answer_factory is not None:
        ask = answer_factory(corpus)
        t0 = timer()
        results.append(_timed("llm_citation_format", lambda: check_llm_citation(lambda: ask(CANARY_QUERIES[4]["question"], permissive=True)[:2]), timer))
        timings["llm_per_query_s"] = timer() - t0
        info = []
        for q in CANARY_QUERIES:
            ans, n_ctx, abstained = ask(q["question"])
            ok = (abstained if q["expect"] is None else (not abstained and all(e.lower() in ans.lower() for e in q["expect"])))
            info.append({"id": q["id"], "kind": q["kind"], "ok": bool(ok), "answer": ans[:120]})
        results.append(CheckResult("canary_queries_info", True, f"{sum(i['ok'] for i in info)}/{len(info)} canary queries behaved as expected (informational)", soft=True, detail={"queries": info}))
        first_full, _, _ = ask(CANARY_QUERIES[0]["question"])  # the same query again, at the pinned decoding options
        again, _, _ = ask(CANARY_QUERIES[0]["question"])
        results.append(CheckResult("determinism_repeat", True, "identical on repeat (temperature 0, fixed seed)" if first_full == again else
                                   "answers DIFFER on an identical repeat at temperature 0: expected on a GPU (low variance, not bit-identical); the judge kappa carries this noise",
                                   soft=True, detail={"identical": first_full == again}))
        smoke = getattr(ask, "smoke", None)
        if smoke is not None:
            results.append(_timed("report_build_smoke", lambda: smoke(root), timer))
    if judge is not None:
        results.append(_timed("judge_labels", lambda: check_judge(judge), timer))
    results.append(check_timing(timings, limits))
    hard = [r for r in results if not r.soft]
    report = {"passed": all(r.ok for r in hard), "checks": [asdict(r) for r in results], "timings": timings, "models": models or {"stub": True},
              "touched": {"bench": False, "ledger": False, "note": "canary uses its own corpus under this directory only"}}
    (root / "canary_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report
