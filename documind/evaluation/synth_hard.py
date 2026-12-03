"""Paraphrase-hard benchmark (80 queries) that reuses the main benchmark's evidence.

Why: on the lexical benchmark BM25 is near ceiling, so it cannot show *when* dense retrieval or
fusion helps. This split removes the lexical shortcut and adds queries only a vision component can answer.

  ph_text      50  paraphrases of existing factoid / policy-version / table queries (same evidence spans)
  ph_visual    20  answer exists only in pixels: stamp, signature, checkbox count, a bar's labelled value
  ph_conflict  10  prose and chart disagree; the document states the chart is authoritative

Overlap rule (enforced, generation fails if violated): a query may share at most ONE content token
with its evidence, *excluding declared anchor tokens*. Anchors are the identifiers that must be
present for the query to be answerable at all (a product name, a system name, a form number); without them
"battery life of the Aurora X200" could not be tied to a table row. The rule as originally
written ("<=1 shared token") is unsatisfiable for such queries, so anchors are declared per query
and stored in ``meta['anchors']`` for audit.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

from PIL import Image, ImageDraw

from documind.evaluation.benchmark import Query, load_benchmark, save_benchmark
from documind.evaluation.synth import FILLER, SPEC_HEADER, SYSTEMS, REGIONS, _font, _num_answer, _render_chart
from documind.text import tokenize

MAX_NON_ANCHOR_OVERLAP = 1

FAMILY_PARA = {
    "Backups": "What is the gap between consecutive snapshots of the {sys} datastore?",
    "Access reviews": "What cadence does the steward of {sys} follow for auditing who may log in?",
    "Support": "How soon must an engineer acknowledge an urgent {sys} incident?",
    "Retention": "How long does the {sys} audit trail survive prior to being erased?",
    "Credentials": "What is the renewal period for programmatic secrets used by {sys}?",
}
POLICY_PARA = {
    "remote_work": ["What's the ceiling on weekdays spent working from home right now?",
                    "Under the newest rules, how many days out of five may staff be away from the office?"],
    "meal_expense": ["How much can a traveller spend on food each day while on a work trip, at current rates?",
                     "What per-diem applies to dining on company journeys in 2025?"],
    "device_refresh": ["After how long does the firm swap out portable computers it issues?",
                       "What is the current hardware renewal cycle for notebooks?"],
    "pto_carryover": ["How much leave left unspent can roll into the following twelve months?",
                      "Under the latest holiday-allowance rules, what balance may be rolled forward?"],
    "oncall": ["What extra pay does a developer get for covering the pager for seven days?",
               "How many dollars is the standby allowance for each rota stint under current rules?"],
}
TABLE_PARA = {
    "battery": "For how long can the {p} run unplugged?",
    "weight": "How much mass does the {p} have when you carry it?",
    "price": "What does the {p} set a buyer back?",
    "warranty": "How extensive is the coverage period promised for the {p}?",
}
SIGNERS = ["Maria Chen", "Omar Haddad", "Priya Nair", "Lukas Berg", "Aiko Tanaka", "Sofia Rossi", "Tariq Aziz", "Hana Kim", "Diego Silva", "Elena Petrova", "Noah Fischer", "Amara Okafor"]
BOX_LABELS = ["Budget reviewed", "Legal cleared", "Security approved"]
NUM_WORDS = ["zero", "one", "two", "three"]
TEAMS = ["Alpha", "Bravo", "Charlie", "Delta", "Echo", "Foxtrot", "Golf", "Hotel", "India", "Juliet", "Kilo", "Lima"]


def content_overlap(query: str, evidence_texts: list[str], anchors: list[str]) -> set[str]:
    qt = set(tokenize(query))
    et: set[str] = set()
    for t in evidence_texts:
        et |= set(tokenize(t))
    at: set[str] = set()
    for a in anchors:
        at |= set(tokenize(a))
    return (qt & et) - at


def _render_form(path: Path, k: int, status: str, ticks: list[bool], signer: str) -> None:
    img = Image.new("RGB", (900, 640), "white")
    d = ImageDraw.Draw(img)
    d.text((60, 30), f"Approval Form {k}", fill="black", font=_font(40))
    for i, (lab, t) in enumerate(zip(BOX_LABELS, ticks)):
        y = 140 + i * 90
        d.rectangle([60, y, 100, y + 40], outline="black", width=4)
        if t:  # a drawn tick: only pixels, no text, so OCR cannot see the state
            d.line([66, y + 6, 94, y + 34], fill="black", width=5)
            d.line([94, y + 6, 66, y + 34], fill="black", width=5)
        d.text((130, y + 2), lab, fill="black", font=_font(32))
    d.text((60, 480), "Signed by:", fill="black", font=_font(32))
    d.text((290, 472), signer, fill=(20, 40, 160), font=_font(44))
    stamp = Image.new("RGBA", (360, 120), (255, 255, 255, 0))
    sd = ImageDraw.Draw(stamp)
    sd.rectangle([2, 2, 357, 117], outline=(190, 20, 20, 255), width=6)
    sd.text((24, 34), status, fill=(190, 20, 20, 255), font=_font(52))
    stamp = stamp.rotate(10, expand=True, resample=Image.BICUBIC)
    img.paste(stamp, (520, 120), stamp)
    img.save(path)
    Path(str(path) + ".desc.txt").write_text("scanned form with checkboxes, a stamp and a signature", encoding="utf-8")


def generate_hard(out_dir: str | Path, seed: int = 7, n_systems: int = 5, n_tables: int = 15, n_forms: int = 5, n_charts: int = 5) -> dict:
    out = Path(out_dir)
    corpus = out / "corpus"
    main = load_benchmark(out / "benchmark.jsonl")
    docs_text = {}  # evidence text lookup for overlap checks is by quote, so no corpus parse is needed
    rng = random.Random(seed + 1000)
    for sub in ("forms", "hr", "ledger", "figures"):
        (corpus / sub).mkdir(parents=True, exist_ok=True)
    qs: list[Query] = []

    def add(type_, group, question, evidence, answer, anchors, evidence_texts):
        ov = content_overlap(question, evidence_texts, anchors)
        if len(ov) > MAX_NON_ANCHOR_OVERLAP:
            raise ValueError(f"overlap rule violated ({sorted(ov)}): {question!r}")
        qs.append(Query(f"h{len(qs) + 1:04d}", type_, question, True, evidence, answer, group=group,
                        meta={"anchors": anchors, "overlap": sorted(ov)}))

    by = lambda t: sorted((q for q in main if q.type == t), key=lambda q: q.qid)

    # ---- service-fact paraphrases (n_systems x 5 families; default 25, max 40) --------------------------
    facts = {(q.meta["sys"], q.meta["family"]): q for q in by("factoid_text")}
    for sys_ in SYSTEMS[:n_systems]:
        for fam, tmpl in FAMILY_PARA.items():
            src = facts[(sys_, fam)]
            add("ph_text", "paraphrase_hard", tmpl.format(sys=sys_), src.evidence, src.answer, [sys_],
                [x for it in src.evidence for x in it["quotes"]])
    # ---- 10 policy-version paraphrases ---------------------------------------------------------------
    pols = {}
    for q in by("adversarial_version"):
        pols.setdefault(q.meta["slug"], q)
    for slug, paras in POLICY_PARA.items():
        src = pols[slug]
        for p in paras:
            add("ph_text", "paraphrase_hard", p, src.evidence, src.answer, [], [x for it in src.evidence for x in it["quotes"]])
    # ---- 15 table paraphrases ---------------------------------------------------------------------------
    for src in by("table_lookup")[:n_tables]:
        prod, attr = src.meta["product"], src.meta["attr"]
        add("ph_text", "paraphrase_hard", TABLE_PARA[attr].format(p=prod), src.evidence, src.answer, [prod],
            [x for it in src.evidence for x in it["quotes"]])

    # ---- 20 visual-only: 15 form queries + 5 labelled-bar queries ------------------------------------------------
    statuses = ["APPROVED", "REJECTED", "PENDING", "APPROVED", "REJECTED"]
    for k in range(1, n_forms + 1):
        status, signer = statuses[(k - 1) % len(statuses)], SIGNERS[(k - 1) % len(SIGNERS)]
        ticks = [rng.random() < 0.5 for _ in BOX_LABELS]
        img_name = f"form_{k}.png"
        _render_form(corpus / "figures" / img_name, k, status, ticks, signer)
        doc, alt = f"forms/approval_form_{k}.md", f"Scanned approval form {k}"
        (corpus / doc).write_text("\n\n".join([
            f"# Approval Form {k}", rng.choice(FILLER), "## Scan", f"![{alt}](../figures/{img_name})", "## Notes", rng.choice(FILLER)]) + "\n", encoding="utf-8")
        anch = ["approval", "form", str(k)]
        ev = lambda needs: [{"doc": doc, "kind": "image", "image": img_name, "needs": needs}]
        add("ph_visual", "visual_only", f"What decision is stamped on approval form {k}?", ev([status]), {"kind": "groups", "groups": [[status]]}, anch, [alt])
        n = sum(ticks)
        add("ph_visual", "visual_only", f"How many of the review boxes are ticked on approval form {k}?", ev([]), {"kind": "groups", "groups": [[str(n), NUM_WORDS[n]]]}, anch, [alt])
        add("ph_visual", "visual_only", f"Whose handwriting is on the signature line of approval form {k}?", ev([["Signed", signer]]), {"kind": "groups", "groups": [[signer]]}, anch, [alt])
    for team in TEAMS[:n_charts]:
        vals = {q: float(v) for q, v in zip(["Q1", "Q2", "Q3", "Q4"], rng.sample(range(10, 61), 4))}
        img_name = f"headcount_{team.lower()}.png"
        _render_chart(corpus / "figures" / img_name, f"Headcount by Quarter - Team {team}", vals, desc="bar chart")
        doc, alt = f"hr/headcount_{team.lower()}.md", f"Figure 1. Team {team} headcount by quarter"
        (corpus / doc).write_text("\n\n".join([f"# Team {team} Headcount", rng.choice(FILLER), f"![{alt}](../figures/{img_name})", rng.choice(FILLER)]) + "\n", encoding="utf-8")
        q = rng.choice(list(vals))
        add("ph_visual", "visual_only", f"What number is shown for the bar labeled '{q}' on the Team {team} headcount chart?",
            [{"doc": doc, "kind": "image", "image": img_name, "needs": [[q, f"{vals[q]:.1f}"]]}],
            {"kind": "groups", "groups": _num_answer(vals[q])}, ["team", team, "headcount"], [alt])

    # ---- 10 cross-modal conflicts --------------------------------------------------------------------------------
    for k in range(1, 6):
        img_vals = {r: round(rng.uniform(2.0, 20.0), 1) for r in REGIONS}
        r1, r2 = rng.sample(REGIONS, 2)
        txt = {}
        for r in (r1, r2):
            while True:
                v = round(img_vals[r] + rng.choice([-1, 1]) * rng.uniform(1.5, 4.0), 1)
                if v > 0 and v != img_vals[r] and v not in img_vals.values():
                    txt[r] = v
                    break
        img_name = f"ledger_{k}.png"
        _render_chart(corpus / "figures" / img_name, f"Audited Revenue by Region - Note {k} (USD M)", img_vals)
        doc, alt = f"ledger/ledger_note_{k}.md", f"Figure 1. Audited revenue by region, ledger note {k}"
        s = {r: f"Prose summary: {r} revenue was {txt[r]:.1f} million." for r in (r1, r2)}
        (corpus / doc).write_text("\n\n".join([
            f"# Regional Ledger Note {k}", "## Summary",
            f"{s[r1]} {s[r2]} Figures shown in the chart come from the audited ledger and supersede any figure quoted in prose.",
            "## Chart", f"![{alt}](../figures/{img_name})", "## Notes", rng.choice(FILLER)]) + "\n", encoding="utf-8")
        for r in (r1, r2):
            ans = _num_answer(img_vals[r])
            ans_spec = {"kind": "groups", "groups": ans, "forbid": [f"{txt[r]:.1f}"], "conflict": {"text_value": f"{txt[r]:.1f}", "image_value": f"{img_vals[r]:.1f}"}}
            add("ph_conflict", "conflict", f"What is the verified intake for {r} in ledger note {k}?",
                [{"doc": doc, "kind": "image", "image": img_name, "needs": [[r, f"{img_vals[r]:.1f}"]]},
                 {"doc": doc, "kind": "text", "quotes": [s[r]]}],
                ans_spec, ["ledger", "note", str(k), r], [alt, s[r]])

    # ---- splits, save, report overlap contrast with the lexical benchmark ---------------------------------------
    by_type: dict[str, list[Query]] = {}
    for q in qs:
        by_type.setdefault(q.type, []).append(q)
    for lst in by_type.values():
        rng.shuffle(lst)
        for i, q in enumerate(lst):
            q.split = "dev" if i < round(0.4 * len(lst)) else "test"
    save_benchmark(qs, out / "paraphrase_hard.jsonl")

    def mean_overlap(queries, with_anchor_removal):
        v = []
        for q in queries:
            texts = [x for it in q.evidence if it["kind"] == "text" for x in it["quotes"]]
            if texts:
                v.append(len(content_overlap(q.question, texts, q.meta.get("anchors", []) if with_anchor_removal else [])))
        return sum(v) / max(len(v), 1)

    lex = [q for q in main if q.type in ("factoid_text", "adversarial_version", "table_lookup", "exact_id", "multi_doc")]
    ph = [q for q in qs if q.type == "ph_text"]
    meta = {
        "n": len(qs), "by_type": {t: len(v) for t, v in by_type.items()},
        "mean_content_tokens_shared_with_evidence": {
            "lexical_benchmark": round(mean_overlap(lex, False), 2),
            "paraphrase_hard_raw": round(mean_overlap(ph, False), 2),
            "paraphrase_hard_excluding_anchors": round(mean_overlap(ph, True), 2),
        },
        "max_non_anchor_overlap": max(len(q.meta["overlap"]) for q in qs),
    }
    (out / "hard_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta
