"""Turn traces into metrics, failure counts and channel attribution."""
from __future__ import annotations

from collections import Counter, defaultdict

from documind.evaluation.benchmark import EvidenceResolver, Query
from documind.evaluation.metrics import bootstrap_ci, citation_metrics, retrieval_metrics, score_answer
from documind.evaluation.stats import wilson
from documind.evaluation.taxonomy import LABELS, STAGE, classify
from documind.index import HybridIndex


def _ci(vals):
    """Percentile bootstrap, for continuous per-query scores (precision, MRR, nDCG)."""
    m, lo, hi = bootstrap_ci(vals)
    return {"mean": m, "lo": lo, "hi": hi, "n": len(vals)}


def _wil(vals):
    """Wilson interval, for proportions (hit rate, abstention rate, accuracy): valid at 0%/100% and small n."""
    v = [bool(x) for x in vals]
    m, lo, hi = wilson(sum(v), len(v))
    return {"mean": m, "lo": lo, "hi": hi, "n": len(v)}


def conflict_summary(rows_in: list[dict]) -> dict:
    """Cross-modal conflicts: which modality does the system trust? ``rows_in`` are per-query dicts."""
    n = len(rows_in)
    out = {"n": n, "image_ranked_above_text": 0, "text_ranked_above_image": 0, "only_one_retrieved": 0,
           "answer_followed_image": 0, "answer_followed_text": 0, "answer_mixed": 0, "answer_neither": 0, "abstained": 0}
    for r in rows_in:
        ri, rt = r["rank_image"], r["rank_text"]
        if ri and rt:
            out["image_ranked_above_text" if ri < rt else "text_ranked_above_image"] += 1
        else:
            out["only_one_retrieved"] += 1
        if r["abstained"]:
            out["abstained"] += 1
        elif r.get("score") is not None:
            sc = r["score"]
            got_img = sc["matched"] == sc["total"]
            out["answer_mixed" if got_img and sc["picked_forbidden"] else "answer_followed_image" if got_img else "answer_followed_text" if sc["picked_forbidden"] else "answer_neither"] += 1
    return out


def analyze(records: list[dict], queries: list[Query], index: HybridIndex, split: str | None = None) -> dict:
    qmap = {q.qid: q for q in queries}
    by_id = {c.chunk_id: c for c in index.chunks}
    res = EvidenceResolver(index.docs)
    rows = []
    for r in records:
        q = qmap[r["qid"]]
        if split and q.split != split:
            continue
        k = r["k"]
        cands = [by_id[i] for i in r["candidate_ids"]]
        ctx = cands[:k]
        row = {"qid": q.qid, "type": q.type, "answerable": q.answerable, "abstained": r["abstained"], "full": r["stage"] == "full"}
        row["tax"] = classify(r, q, by_id, index.chunks, res)
        if q.answerable:
            row["ret"] = retrieval_metrics(cands, q.evidence, res, k)
            row["ret5"] = row["ret"]
            row["channels"] = {}
            for ch, ids in r["channel_top"].items():
                cc = [by_id[i] for i in ids[:k]]
                row["channels"][ch] = retrieval_metrics(cc, q.evidence, res, k)["hit"]
            row["fused_hit"] = row["ret"]["hit"]
            if q.type == "ph_conflict":
                img_it = next(it for it in q.evidence if it["kind"] == "image")
                txt_it = next(it for it in q.evidence if it["kind"] == "text")
                rank = lambda it: next((i + 1 for i, c in enumerate(cands) if res.covers(c, it)), None)
                row["conflict"] = {"rank_image": rank(img_it), "rank_text": rank(txt_it), "abstained": r["abstained"], "score": None}
            if row["full"] and not r["abstained"]:
                sc = score_answer(r["answer"], q.answer)
                row["answer_correct"] = sc["correct"]
                if "conflict" in row:
                    row["conflict"]["score"] = sc
                cited = [by_id[i] for i in r["citations"] if i in by_id]
                row["cit"] = citation_metrics(cited, q.evidence, res)
        rows.append(row)

    def agg(sub):
        ans = [x for x in sub if x["answerable"]]
        out = {"n": len(sub), "n_answerable": len(ans)}
        if ans:
            for key in ("hit", "complete", "doc_hit"):
                out[key] = _wil([x["ret"][key] for x in ans])
            for key in ("evidence_recall", "precision", "mrr", "ndcg"):
                out[key] = _ci([float(x["ret"][key]) for x in ans])
            if any(x["full"] for x in ans):
                out["answer_accuracy"] = _wil([x.get("answer_correct", False) for x in ans])
                answered = [x for x in ans if "cit" in x]
                if answered:
                    out["citation_correct"] = _wil([x["cit"]["correct"] for x in answered])
                    out["citation_precision"] = _ci([x["cit"]["precision"] for x in answered])
            out["false_abstain_rate"] = _wil([x["abstained"] for x in ans])
        un = [x for x in sub if not x["answerable"]]
        if un:
            out["abstain_on_unanswerable"] = _wil([x["abstained"] for x in un])
        out["failures"] = dict(Counter(x["tax"]["label"] for x in sub))
        out["success_rate"] = sum(x["tax"]["label"] in ("ok", "correct_abstention") for x in sub) / max(len(sub), 1)
        return out

    types = sorted({x["type"] for x in rows})
    result = {
        "overall": agg(rows),
        "by_type": {t: agg([x for x in rows if x["type"] == t]) for t in types},
        "taxonomy": dict(Counter(x["tax"]["label"] for x in rows)),
        "taxonomy_by_type": {t: dict(Counter(x["tax"]["label"] for x in rows if x["type"] == t)) for t in types},
        "stage_counts": dict(Counter(x["tax"]["stage"] for x in rows if x["tax"]["stage"] != "ok")),
        "unguarded_wrong": sum(x["tax"].get("unguarded", False) for x in rows),
        "safe_failures": sum(x["tax"].get("safe", False) for x in rows),
        "channels": channel_attribution(rows),
        "full": any(x["full"] for x in rows),
        "split": split or "all",
    }
    conf = [x["conflict"] for x in rows if "conflict" in x]
    if conf:
        result["conflict"] = conflict_summary(conf)
    result["per_query"] = {x["qid"]: {"type": x["type"], "answerable": x["answerable"], "abstained": x["abstained"],
                                      **({"hit": x["ret"]["hit"], "complete": x["ret"]["complete"]} if x["answerable"] else {})} for x in rows}
    result["rows"] = rows
    return result


def channel_attribution(rows) -> dict:
    """Per query type: recall@k of each channel alone, of the fused list, and the share of
    queries only one channel could solve (its *unique* contribution)."""
    out: dict[str, dict] = {}
    groups = defaultdict(list)
    for x in rows:
        if x["answerable"]:
            groups[x["type"]].append(x)
            groups["ALL"].append(x)
    for t, xs in groups.items():
        chans = sorted({c for x in xs for c in x["channels"]})
        d = {"n": len(xs), "fused": sum(x["fused_hit"] for x in xs) / len(xs), "alone": {}, "unique": {}}
        d["oracle_union"] = sum(any(x["channels"].get(c, False) for c in chans) for x in xs) / len(xs)
        for c in chans:
            d["alone"][c] = sum(x["channels"].get(c, False) for x in xs) / len(xs)
            d["unique"][c] = sum(
                x["channels"].get(c, False) and not any(x["channels"].get(o, False) for o in chans if o != c) for x in xs
            ) / len(xs)
        out[t] = d
    return out
