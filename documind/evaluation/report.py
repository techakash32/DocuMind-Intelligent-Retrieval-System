"""Build report.md and a self-contained dashboard.html (no JS libraries, no network) from a run dir.

Run dir files (all optional except analysis.json): analysis.json, chunking.json, fusion.json,
gate.json, run_meta.json.
"""
from __future__ import annotations

import html
import json
from pathlib import Path

from documind.evaluation.taxonomy import LABELS, STAGE

STAGE_COLOR = {"retrieval": "#d9822b", "vision": "#8a5cc2", "generation": "#c94f4f", "guardrail": "#2f7fb8", "ok": "#3d9a5b"}
LABEL_TEXT = {
    "ok": "ok", "correct_abstention": "correct abstention",
    "R1_missed_evidence": "R1 missed evidence", "R2_wrong_modality": "R2 wrong modality",
    "R3_partial_retrieval": "R3 partial retrieval", "R4_chunk_fragmented": "R4 chunk fragmented / not indexed",
    "R5_ranked_below_cutoff": "R5 ranked below cutoff", "V1_vision_extraction_miss": "V1 vision extraction miss",
    "G1_hallucination": "G1 hallucination", "G2_wrong_answer": "G2 wrong answer",
    "G3_incomplete_answer": "G3 incomplete answer", "G4_wrong_citation": "G4 wrong citation",
    "G5_missing_citation": "G5 missing citation", "A1_unsupported_answer": "A1 unsupported answer (should abstain)",
    "A2_over_abstention": "A2 over-abstention",
}


def _load(d: Path, name: str):
    p = d / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _pct(ci) -> str:
    if not ci:
        return "n/a"
    return f"{100 * ci['mean']:.1f}% <span class=ci>[{100 * ci['lo']:.0f}-{100 * ci['hi']:.0f}]</span>"


def _pct_plain(ci) -> str:
    return "n/a" if not ci else f"{100 * ci['mean']:.1f}% [{100 * ci['lo']:.0f}-{100 * ci['hi']:.0f}]"


def _f(x) -> str:
    return "-" if x is None else f"{100 * x:.0f}%"


def build_report(run_dir: str | Path) -> tuple[Path, Path]:
    d = Path(run_dir)
    A, chunk, fusion, gate, meta = (_load(d, n) for n in ("analysis.json", "chunking.json", "fusion.json", "gate_report.json", "run_meta.json"))
    FM = _load(d, "fusion_matrix.json")
    if A is None:
        raise FileNotFoundError(f"{d}/analysis.json not found; run `documind eval run` first")
    meta = meta or {}
    stub = bool(meta.get("stub_models"))
    o = A["overall"]
    full = A.get("full")
    k = meta.get("k", 5)

    # ------------------------------------------------------------------ markdown
    md = [f"# DocuMind evaluation report", ""]
    if stub:
        md += ["> **WARNING: offline stand-in models were used (hash embeddings / stub CLIP). These numbers verify that the pipeline runs; they are NOT retrieval-quality results. Do not cite them.**", ""]
    md += [f"- split: `{A.get('split')}` | queries: {o['n']} ({o['n_answerable']} answerable) | k={k}",
           f"- text embedder: `{meta.get('text_embedder')}` | clip: `{meta.get('clip_embedder')}` | vision: `{meta.get('vision')}` | chunking: `{meta.get('strategy')}` | LLM: `{meta.get('llm', 'retrieval-only run')}`",
           f"- 95% bootstrap CIs in brackets", ""]
    md += ["## Headline", "", "| metric | value |", "|---|---|"]
    for key, name in (("hit", f"Evidence hit@{k} (chunk-level)"), ("complete", f"Complete evidence@{k}"), ("doc_hit", f"Doc-level hit@{k} (coarse)"),
                      ("precision", f"Precision@{k}"), ("mrr", "MRR"), ("ndcg", f"nDCG@{k}"),
                      ("answer_accuracy", "Answer accuracy"), ("citation_correct", "Citation correctness"),
                      ("abstain_on_unanswerable", "Abstained on unanswerable"), ("false_abstain_rate", "False abstention (answerable)")):
        if key in o:
            md.append(f"| {name} | {_pct_plain(o[key])} |")
    md += ["", "## By query type", "", f"| type | n | hit@{k} | complete@{k} | doc hit@{k} |" + (" answer acc | cite ok |" if full else ""),
           "|---|---|---|---|---|" + ("---|---|" if full else "")]
    for t, v in A["by_type"].items():
        if "hit" in v:
            row = f"| {t} | {v['n']} | {_pct_plain(v['hit'])} | {_pct_plain(v['complete'])} | {_pct_plain(v['doc_hit'])} |"
            if full:
                row += f" {_pct_plain(v.get('answer_accuracy'))} | {_pct_plain(v.get('citation_correct'))} |"
        else:
            row = f"| {t} | {v['n']} | - | - | - |" + (f" abstained {_pct_plain(v.get('abstain_on_unanswerable'))} | |" if full else "")
        md.append(row)
    md += ["", "## Failure taxonomy", "", "| label | stage | count |", "|---|---|---|"]
    for lab in LABELS:
        if A["taxonomy"].get(lab):
            md.append(f"| {LABEL_TEXT[lab]} | {STAGE[lab]} | {A['taxonomy'][lab]} |")
    md += ["", f"Answered wrongly without the evidence (gate should have stopped it): **{A.get('unguarded_wrong', 0)}**; "
               f"failed safely by abstaining: **{A.get('safe_failures', 0)}**.", "",
           "## Which channel contributes? (hit@k per query type)", "",
           "| type | n | " + " | ".join(f"{c} alone" for c in ("bm25", "dense", "clip")) + " | fused | oracle union | unique: bm25 / dense / clip |", "|---|---|---|---|---|---|---|---|"]
    for t, v in A["channels"].items():
        a, u = v["alone"], v["unique"]
        md.append(f"| {t} | {v['n']} | {_f(a.get('bm25'))} | {_f(a.get('dense'))} | {_f(a.get('clip'))} | {_f(v['fused'])} | {_f(v['oracle_union'])} | {_f(u.get('bm25'))} / {_f(u.get('dense'))} / {_f(u.get('clip'))} |")
    if chunk:
        md += ["", "## Chunking ablation", "", f"| strategy | chunks | mean chars | fragmentation | hit@{k} | complete@{k} | doc hit@{k} | MRR |", "|---|---|---|---|---|---|---|---|"]
        for name, v in chunk.items():
            md.append(f"| {name} | {v['n_chunks']} | {v['mean_chars']:.0f} | {100 * v['fragmentation']:.1f}% | {_pct_plain(v['hit@k'])} | {_pct_plain(v['complete@k'])} | {_pct_plain(v['doc_hit@k'])} | {v['mrr']['mean']:.3f} |")
    if chunk:
        from documind.evaluation.ablations import chunking_paired

        if all("per_query" in v for v in chunk.values()):
            md += ["", "### Chunking: paired comparisons (complete@k, exact McNemar, Holm-adjusted)", "", "| A vs B | diff [95% CI] | only A / only B | p | p (Holm) |", "|---|---|---|---|---|"]
            for r in chunking_paired(chunk):
                md.append(f"| {r['a']} vs {r['b']} | {100 * r['diff']:+.1f} pts [{100 * r['ci'][0]:+.0f}, {100 * r['ci'][1]:+.0f}] | {r['only_a']} / {r['only_b']} | {r['p']:.4f} | {r['p_holm']:.4f} |")
    if FM:
        ch = FM["channels"]
        md += ["", f"## Fusion matrix: hit@{FM['k']} by query group x channel (Wilson 95% CI)", "", "| group | n | " + " | ".join(ch) + " |", "|---|---|" + "---|" * len(ch)]
        for g, row in FM["matrix"].items():
            md.append(f"| {g} | {row[ch[0]]['n']} | " + " | ".join(f"{100 * row[c]['hit']['mean']:.0f}% [{100 * row[c]['hit']['lo']:.0f}-{100 * row[c]['hit']['hi']:.0f}]" for c in ch) + " |")
        md += ["", "| group | fused vs | diff | only fused / only other | p | p (Holm) |", "|---|---|---|---|---|---|"]
        for r in FM["paired"]:
            md.append(f"| {r['group']} | {r['b']} | {100 * r['diff']:+.1f} pts | {r['only_a']} / {r['only_b']} | {r['p']:.4f} | {r['p_holm']:.4f} |")
    if A.get("conflict"):
        c = A["conflict"]
        md += ["", "## Cross-modal conflicts (text and chart disagree; the document says the chart is authoritative)", "",
               f"n={c['n']} | image ranked above text: {c['image_ranked_above_text']} | text above image: {c['text_ranked_above_image']} | only one retrieved: {c['only_one_retrieved']}",
               f"answer followed image: {c['answer_followed_image']} | followed text: {c['answer_followed_text']} | mixed: {c['answer_mixed']} | neither: {c['answer_neither']} | abstained: {c['abstained']}"]
    if fusion:
        md += ["", "## Fusion / channel ablation", "", f"| config | hit@{k} | complete@{k} | MRR |", "|---|---|---|---|"]
        for name, v in fusion.items():
            md.append(f"| `{name}` | {_pct_plain(v['hit@k'])} | {_pct_plain(v['complete@k'])} | {v['mrr']['mean']:.3f} |")
    if gate:
        md += ["", "## Abstention gate (fit on dev, evaluated on held-out test)", "", "| | abstain on unanswerable | false abstain on answerable |", "|---|---|---|"]
        for key in ("dev_calibrated", "test_calibrated", "test_uncalibrated_default"):
            g = gate[key]
            md.append(f"| {key} | {_f(g['abstain_on_unanswerable'])} (n={g['n_unanswerable']}) | {_f(g['false_abstain_on_answerable'])} (n={g['n_answerable']}) |")
    md_path = d / "report.md"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")

    # ---------------------------------------------------------------------- html
    def bar(label, n, mx, color):
        w = 100 * n / mx if mx else 0
        return f"<div class=row><span class=lab>{html.escape(label)}</span><span class=track><span class=fill style='width:{w:.1f}%;background:{color}'></span></span><span class=num>{n}</span></div>"

    fails = [(l, A["taxonomy"].get(l, 0)) for l in LABELS if A["taxonomy"].get(l, 0)]
    mx = max([n for _, n in fails] + [1])
    bars = "".join(bar(LABEL_TEXT[l], n, mx, STAGE_COLOR[STAGE[l]]) for l, n in fails)
    legend = "".join(f"<span class=chip><i style='background:{c}'></i>{s}</span>" for s, c in STAGE_COLOR.items())

    def cards():
        items = [("Evidence hit@" + str(k), o.get("hit")), ("Complete evidence", o.get("complete")), ("Doc-level hit (coarse)", o.get("doc_hit"))]
        if full:
            items += [("Answer accuracy", o.get("answer_accuracy")), ("Citation correct", o.get("citation_correct"))]
        items += [("Abstains on unanswerable", o.get("abstain_on_unanswerable"))]
        return "".join(f"<div class=card><div class=big>{_pct(ci)}</div><div class=sub>{n}</div></div>" for n, ci in items if ci)

    types = list(A["taxonomy_by_type"])
    present = [l for l in LABELS if any(A["taxonomy_by_type"][t].get(l) for t in types) and l not in ("ok", "correct_abstention")]
    head = "".join(f"<th>{html.escape(LABEL_TEXT[l].split(' ')[0])}</th>" for l in present)
    body = ""
    for t in types:
        tot = sum(A["taxonomy_by_type"][t].values())
        cells = ""
        for l in present:
            n = A["taxonomy_by_type"][t].get(l, 0)
            a = min(1.0, n / max(tot, 1) * 2.5)
            cells += f"<td style='background:rgba(201,79,79,{a:.2f})'>{n or ''}</td>"
        body += f"<tr><th>{t}</th><td>{tot}</td>{cells}</tr>"
    heat = f"<table><tr><th>query type</th><th>n</th>{head}</tr>{body}</table><p class=note>" + " &nbsp; ".join(f"<b>{LABEL_TEXT[l].split(' ')[0]}</b> {html.escape(' '.join(LABEL_TEXT[l].split(' ')[1:]))}" for l in present) + "</p>"

    def table(headers, rows):
        return "<table><tr>" + "".join(f"<th>{h}</th>" for h in headers) + "</tr>" + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows) + "</table>"

    chan = table(["type", "n", "bm25", "dense", "clip", "fused", "oracle union"],
                 [[t, v["n"], _f(v["alone"].get("bm25")), _f(v["alone"].get("dense")), _f(v["alone"].get("clip")), _f(v["fused"]), _f(v["oracle_union"])] for t, v in A["channels"].items()])
    extra = ""
    if chunk:
        extra += "<h2>Chunking ablation</h2>" + table(["strategy", "chunks", "fragmentation", f"hit@{k}", f"complete@{k}", f"doc hit@{k}"],
            [[n, v["n_chunks"], f"{100 * v['fragmentation']:.1f}%", _pct(v["hit@k"]), _pct(v["complete@k"]), _pct(v["doc_hit@k"])] for n, v in chunk.items()])
    if fusion:
        extra += "<h2>Fusion / channel ablation</h2>" + table(["config", f"hit@{k}", f"complete@{k}"],
            [[f"<code>{html.escape(n)}</code>", _pct(v["hit@k"]), _pct(v["complete@k"])] for n, v in fusion.items()])
    banner = "<div class=warn><b>Offline stand-in models.</b> Hash embeddings / stub CLIP were used. This verifies the pipeline runs; these numbers are not retrieval-quality results.</div>" if stub else ""
    page = f"""<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>DocuMind evaluation</title><style>
:root{{--bg:#fff;--fg:#1d2025;--mut:#667;--card:#f3f4f7;--line:#dde;--warn:#fff3cd;--warnfg:#5a4500}}
@media(prefers-color-scheme:dark){{:root{{--bg:#16181c;--fg:#e8eaee;--mut:#9aa;--card:#21242a;--line:#333;--warn:#4a3d10;--warnfg:#ffe9a0}}}}
body{{font:15px/1.5 system-ui,sans-serif;background:var(--bg);color:var(--fg);max-width:1050px;margin:0 auto;padding:24px}}
h1{{margin:0 0 4px}}h2{{margin-top:34px;border-bottom:1px solid var(--line);padding-bottom:4px}}.meta{{color:var(--mut);font-size:13px}}
.cards{{display:flex;flex-wrap:wrap;gap:12px;margin:18px 0}}.card{{background:var(--card);padding:12px 16px;border-radius:10px;min-width:170px}}
.big{{font-size:22px;font-weight:650}}.sub{{color:var(--mut);font-size:12px}}.ci{{font-size:12px;color:var(--mut);font-weight:400}}
.row{{display:flex;align-items:center;gap:10px;margin:4px 0}}.lab{{width:290px;font-size:13px}}.track{{flex:1;background:var(--card);height:16px;border-radius:4px;overflow:hidden}}
.fill{{display:block;height:100%}}.num{{width:34px;text-align:right;font-variant-numeric:tabular-nums}}
table{{border-collapse:collapse;width:100%;font-size:13px;display:block;overflow-x:auto}}th,td{{border:1px solid var(--line);padding:5px 9px;text-align:left}}th{{background:var(--card)}}
.chip{{margin-right:14px;font-size:12px}}.chip i{{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:5px}}
.warn{{background:var(--warn);color:var(--warnfg);padding:10px 14px;border-radius:8px;margin:14px 0}}.note{{color:var(--mut);font-size:12px}}code{{font-size:12px}}
</style></head><body>
<h1>DocuMind evaluation</h1><div class=meta>split <b>{A.get('split')}</b> &middot; {o['n']} queries ({o['n_answerable']} answerable) &middot; k={k} &middot; text <code>{meta.get('text_embedder')}</code> &middot; clip <code>{meta.get('clip_embedder')}</code> &middot; vision <code>{meta.get('vision')}</code> &middot; chunking <code>{meta.get('strategy')}</code> &middot; 95% bootstrap CIs</div>
{banner}<div class=cards>{cards()}</div>
<h2>Failure taxonomy</h2><div>{legend}</div><div style="margin-top:10px">{bars}</div>
<p class=note>Answered wrongly without evidence (gate should have stopped it): <b>{A.get('unguarded_wrong', 0)}</b> &middot; failed safely by abstaining: <b>{A.get('safe_failures', 0)}</b></p>
<h2>Failures by query type</h2>{heat}
<h2>Channel attribution (hit@{k} per channel alone)</h2>{chan}{extra}
</body></html>"""
    html_path = d / "dashboard.html"
    html_path.write_text(page, encoding="utf-8")
    return md_path, html_path


def build_delta(a_dir: str | Path, b_dir: str | Path, a_name: str = "A", b_name: str = "B") -> str:
    """Per-metric, per-type delta table between two runs (e.g. stand-in vs real models). A delta whose
    Wilson/bootstrap intervals overlap is flagged: it is not distinguishable from noise at this n."""
    A, B = _load(Path(a_dir), "analysis.json"), _load(Path(b_dir), "analysis.json")
    if A is None or B is None:
        raise FileNotFoundError("both run dirs need analysis.json")
    ma, mb = _load(Path(a_dir), "run_meta.json") or {}, _load(Path(b_dir), "run_meta.json") or {}

    def cell(x, y):
        if not x or not y:
            return "-"
        d = 100 * (y["mean"] - x["mean"])
        overlap = not (y["lo"] > x["hi"] or x["lo"] > y["hi"])
        return f"{100 * x['mean']:.0f}% -> {100 * y['mean']:.0f}% ({d:+.1f}){' ~' if overlap else ' *'}"

    md = [f"# Delta: {a_name} -> {b_name}", "",
          f"- {a_name}: text `{ma.get('text_embedder')}`, clip `{ma.get('clip_embedder')}`, vision `{ma.get('vision')}`",
          f"- {b_name}: text `{mb.get('text_embedder')}`, clip `{mb.get('clip_embedder')}`, vision `{mb.get('vision')}`",
          "- `*` = 95% intervals do not overlap; `~` = overlap (difference not distinguishable from noise at this n)", ""]
    keys = [("hit", "hit@k"), ("complete", "complete@k"), ("doc_hit", "doc hit@k"), ("answer_accuracy", "answer accuracy"),
            ("citation_correct", "citation correct"), ("abstain_on_unanswerable", "abstain on unanswerable"), ("false_abstain_rate", "false abstention")]
    md += ["## Overall", "", f"| metric | {a_name} -> {b_name} (delta, pts) |", "|---|---|"]
    for k, name in keys:
        if k in A["overall"] and k in B["overall"]:
            md.append(f"| {name} | {cell(A['overall'][k], B['overall'][k])} |")
    md += ["", "## By query type (hit@k)", "", f"| type | n | hit@k | abstain on unanswerable |", "|---|---|---|---|"]
    for t in A["by_type"]:
        if t in B["by_type"]:
            ta, tb = A["by_type"][t], B["by_type"][t]
            md.append(f"| {t} | {ta['n']} | {cell(ta.get('hit'), tb.get('hit'))} | {cell(ta.get('abstain_on_unanswerable'), tb.get('abstain_on_unanswerable'))} |")
    return "\n".join(md) + "\n"


def fusion_markdown(FM: dict, meta: dict) -> str:
    stub = bool(meta.get("stub_models"))
    ch = FM["channels"]
    pc = lambda c: f"{100 * c['mean']:.0f}% [{100 * c['lo']:.0f}-{100 * c['hi']:.0f}]"
    md = ["# Fusion ablation: query group x channel", ""]
    if stub:
        md += ["> **WARNING: the `dense` and `clip` columns come from offline stand-ins (hash embeddings, sidecar-description CLIP). Only the `bm25` column is a real result. `fused` mixes real and stand-in channels. Re-run with `--embedders real`.**", ""]
    md += [f"hit@{FM['k']} (any gold evidence in the top {FM['k']}), Wilson 95% CIs. Text embedder `{meta.get('text_embedder')}`, clip `{meta.get('clip_embedder')}`, vision `{meta.get('vision')}`, image captions {'REMOVED (pixel-only)' if meta.get('no_alt') else 'kept'}.", "",
           "| group | n | " + " | ".join(ch) + " |", "|---|---|" + "---|" * len(ch)]
    for g, row in FM["matrix"].items():
        md.append(f"| {g} | {row[ch[0]]['n']} | " + " | ".join(pc(row[c]["hit"]) for c in ch) + " |")
    md += ["", "## Paired tests (exact McNemar on hit@k; Holm-adjusted across all rows)", "", "| group | fused vs | diff | only fused / only other | p | p (Holm) |", "|---|---|---|---|---|---|"]
    for r in FM["paired"]:
        md.append(f"| {r['group']} | {r['b']} | {100 * r['diff']:+.1f} pts | {r['only_a']} / {r['only_b']} | {r['p']:.4f} | {r['p_holm']:.4f} |")
    return "\n".join(md) + "\n"


STANDIN_OVERESTIMATE_PTS = -15.0  # pre-registered threshold on the OVERALL answerable slice (point < threshold AND 95% CI upper bound < 0)


def build_paired_delta(a_dir: str | Path, b_dir: str | Path, a_name: str = "stand-in", b_name: str = "real") -> str:
    """Paired (same queries) delta of run B minus run A, per metric and per query type, bootstrap CI + exact McNemar p.

    VERDICT RULE (pre-registered): run A is an OVERESTIMATE of run B iff, on the OVERALL answerable slice of hit@k or complete@k, the point delta is
    below -15 pts AND the 95% CI upper bound is below 0. Per-type slices are informational and marked 'noisy': a rule of the form 'any slice below
    -15' fires 47-98% of the time when there is NO true difference (simulated, 11 slices of 6-42 queries), so it cannot be used as a verdict."""
    from documind.evaluation.stats import mcnemar_exact, paired_bootstrap

    A, B = _load(Path(a_dir), "analysis.json"), _load(Path(b_dir), "analysis.json")
    if not A or not B or "per_query" not in A or "per_query" not in B:
        raise FileNotFoundError("both runs need analysis.json with per_query (re-run with the current code)")
    ids = sorted(set(A["per_query"]) & set(B["per_query"]))
    md = [f"# Paired delta: {b_name} minus {a_name}", "",
          f"{len(ids)} queries present in both runs. Negative = {b_name} is worse than {a_name}. 95% bootstrap CI; exact McNemar p.",
          f"**Verdict rule:** {a_name} overestimates {b_name} iff an OVERALL slice has delta < {STANDIN_OVERESTIMATE_PTS:.0f} pts AND CI upper bound < 0. Per-type rows are informational ('noisy' = point below the threshold, not a verdict).", ""]
    verdict: list[str] = []

    def row(label, a, b, overall):
        bs, mc = paired_bootstrap(b, a), mcnemar_exact(b, a)
        point = 100 * bs["mean_diff"]
        strict = point < STANDIN_OVERESTIMATE_PTS and 100 * bs["hi"] < 0
        if overall and strict:
            verdict.append(label)
        mark = "**FLAG**" if (overall and strict) else ("noisy" if point < STANDIN_OVERESTIMATE_PTS else "")
        return f"| {label} | {len(a)} | {100 * sum(a) / len(a):.0f}% -> {100 * sum(b) / len(b):.0f}% | {point:+.1f} [{100 * bs['lo']:+.0f}, {100 * bs['hi']:+.0f}] | {mc['p']:.4f} | {mark} |"

    md += ["| slice | n | rate | delta pts [CI] | p | flag |", "|---|---|---|---|---|---|"]
    for metric in ("hit", "complete"):
        sel = [i for i in ids if A["per_query"][i]["answerable"]]
        md.append(row(f"{metric} (all answerable)", [A["per_query"][i][metric] for i in sel], [B["per_query"][i][metric] for i in sel], True))
        for t in sorted({A["per_query"][i]["type"] for i in sel}):
            st = [i for i in sel if A["per_query"][i]["type"] == t]
            md.append(row(f"{metric} / {t}", [A["per_query"][i][metric] for i in st], [B["per_query"][i][metric] for i in st], False))
    un = [i for i in ids if not A["per_query"][i]["answerable"]]
    if un:
        md.append(row("abstained on unanswerable", [A["per_query"][i]["abstained"] for i in un], [B["per_query"][i]["abstained"] for i in un], False))
    md += ["", (f"**{a_name} OVERESTIMATED {b_name} on: " + ", ".join(verdict) + f". The {b_name} numbers are the primary claim.**") if verdict
           else f"The {a_name} run was not shown to overestimate {b_name} (no overall slice met both conditions; intervals are wide, see the table)."]
    return "\n".join(md) + "\n"
