"""Vision-backend ablation: extraction quality, label->value binding, latency, tokens.

Measured on every benchmark query whose gold evidence is an image with a text-checkable ``needs``
spec. Two separate quantities (they are NOT the same, and OCR typically passes the first and fails the second):

  value_ok    the value(s) the question needs appear somewhere in the extracted text
  binding_ok  each value is ADJACENT to its label on one line (the association survived)

This isolates the *extraction* step: no retrieval, no LLM. Checkbox-state queries have no text-checkable
spec and are reported separately as not gradable here (they need the end-to-end run).
"""
from __future__ import annotations

import numpy as np

from documind.evaluation.metrics import needs_satisfied, token_match
from documind.evaluation.stats import holm, mcnemar_exact, wilson
from documind.text import norm_text


def image_kind(name: str) -> str:
    if name.startswith("ui_"):
        return "screenshot"
    if name.startswith("form_"):
        return "form"
    return "chart"


def _values(needs: list) -> list[str]:
    return [n if isinstance(n, str) else n[1] for n in needs]


def gradable_items(queries) -> list[tuple]:
    """(qid, image_path_key, image_name, needs) for every query with a checkable image need."""
    out = []
    for q in queries:
        for it in q.evidence:
            if it["kind"] == "image" and it.get("needs"):
                out.append((q.qid, it["image"], it["needs"]))
    return out


def vision_ablation(queries, image_paths: dict[str, str], backends: dict, log=print) -> dict:
    """``image_paths``: image file name -> absolute path. ``backends``: name -> backend with .describe()."""
    items = gradable_items(queries)
    ungradable = sum(1 for q in queries for it in q.evidence if it["kind"] == "image" and not it.get("needs"))
    names = sorted({i for _, i, _ in items})
    res: dict[str, dict] = {}
    per_query: dict[str, dict[str, bool]] = {}
    for bname, b in backends.items():
        log(f"  extracting {len(names)} images with {bname} ...")
        ext = {n: b.describe(image_paths[n]) for n in names}
        text = {n: "\n".join(x for x in (r.caption, r.ocr_text) if x) for n, r in ext.items()}  # keep line structure
        lat = [r.latency_s for r in ext.values()]
        toks = [r.tokens for r in ext.values()]
        rows = {}
        for qid, img, needs in items:
            rows[qid] = {
                "kind": image_kind(img),
                "value_ok": all(token_match(norm_text(text[img]), v) for v in _values(needs)),
                "binding_ok": needs_satisfied(text[img], needs, strict=True),
            }
        per_query[bname] = {q: r["binding_ok"] for q, r in rows.items()}
        def rate(sel, key):
            v = [r[key] for r in sel]
            p, lo, hi = wilson(sum(v), len(v))
            return {"mean": p, "lo": lo, "hi": hi, "n": len(v)}
        by_kind = {}
        for k in sorted({r["kind"] for r in rows.values()}):
            sel = [r for r in rows.values() if r["kind"] == k]
            by_kind[k] = {"value_ok": rate(sel, "value_ok"), "binding_ok": rate(sel, "binding_ok")}
        res[bname] = {
            "value_ok": rate(list(rows.values()), "value_ok"), "binding_ok": rate(list(rows.values()), "binding_ok"), "by_kind": by_kind,
            "latency_s": {"mean": float(np.mean(lat)), "median": float(np.median(lat)), "p95": float(np.quantile(lat, 0.95))},
            "tokens_mean": float(np.mean(toks)), "n_images": len(names),
        }
    paired = []
    bn = list(backends)
    for i in range(len(bn)):
        for j in range(i + 1, len(bn)):
            ids = sorted(per_query[bn[i]])
            mc = mcnemar_exact([per_query[bn[i]][q] for q in ids], [per_query[bn[j]][q] for q in ids])
            paired.append({"a": bn[i], "b": bn[j], "metric": "binding_ok", "n": len(ids), "diff": mc["diff"], "only_a": mc["only_a"], "only_b": mc["only_b"], "p": mc["p"]})
    for r, adj in zip(paired, holm([r["p"] for r in paired])):
        r["p_holm"] = adj
    return {"n_queries": len(items), "n_ungradable_checkbox_queries": ungradable, "backends": res, "paired": paired,
            "per_query": per_query, "kinds": {qid: image_kind(img) for qid, img, _ in items}, "groups": {q.qid: q.group for q in queries}}


def vision_markdown(R: dict) -> str:
    pc = lambda c: f"{100 * c['mean']:.0f}% [{100 * c['lo']:.0f}-{100 * c['hi']:.0f}]"
    md = ["# Vision backend ablation", "",
          f"{R['n_queries']} gradable queries (image evidence with a text-checkable spec); {R['n_ungradable_checkbox_queries']} checkbox-state queries need the end-to-end run.",
          "value_ok = needed values present in extracted text; binding_ok = each value adjacent to its label on one line (<= 2 tokens apart), i.e. a text-only reader can tell which is which. Wilson 95% CIs.", "",
          "| backend | value_ok | binding_ok | latency mean / p95 (s/image) | tokens/image |", "|---|---|---|---|---|"]
    for b, v in R["backends"].items():
        md.append(f"| `{b}` | {pc(v['value_ok'])} | {pc(v['binding_ok'])} | {v['latency_s']['mean']:.2f} / {v['latency_s']['p95']:.2f} | {v['tokens_mean']:.0f} |")
    kinds = sorted({k for v in R["backends"].values() for k in v["by_kind"]})
    md += ["", "## By image kind (binding_ok)", "", "| backend | " + " | ".join(kinds) + " |", "|---|" + "---|" * len(kinds)]
    for b, v in R["backends"].items():
        md.append(f"| `{b}` | " + " | ".join(f"{pc(v['by_kind'][k]['binding_ok'])} (n={v['by_kind'][k]['binding_ok']['n']})" if k in v["by_kind"] else "-" for k in kinds) + " |")
    if R["paired"]:
        md += ["", "## Paired comparison on binding_ok (exact McNemar, Holm-adjusted)", "", "| A vs B | diff | only A / only B | p | p (Holm) |", "|---|---|---|---|---|"]
        for r in R["paired"]:
            md.append(f"| `{r['a']}` vs `{r['b']}` | {100 * r['diff']:+.1f} pts | {r['only_a']} / {r['only_b']} | {r['p']:.4f} | {r['p_holm']:.4f} |")
    return "\n".join(md) + "\n"
