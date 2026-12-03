"""CI regression baselines bound to the benchmark COMPOSITION they were measured on.

A baseline without a fingerprint can silently be compared against a different benchmark (more queries, different mix) and pass or fail for the
wrong reason. Each baseline stores the SHA-256 of the benchmark file and the per-type counts; the regression check refuses a mismatch.
"""
from __future__ import annotations

import hashlib
from collections import Counter
from pathlib import Path

from documind.evaluation.benchmark import load_benchmark


def fingerprint(bench_file: Path) -> dict:
    # the hash is CRLF-insensitive: Windows write_text turns the generated benchmark's LF into CRLF, which would otherwise change the fingerprint
    qs = load_benchmark(bench_file)
    return {"file": Path(bench_file).name, "sha256": hashlib.sha256(Path(bench_file).read_bytes().replace(b"\r\n", b"\n")).hexdigest(), "n": len(qs), "by_type": dict(sorted(Counter(q.type for q in qs).items()))}


def composition_diff(old: dict, new: dict) -> list[str]:
    out = []
    if old.get("sha256") == new.get("sha256"):
        return out
    out.append(f"n {old.get('n')} -> {new.get('n')}")
    for t in sorted(set(old.get("by_type", {})) | set(new.get("by_type", {}))):
        a, b = old.get("by_type", {}).get(t, 0), new.get("by_type", {}).get(t, 0)
        if a != b:
            out.append(f"{t}: {a} -> {b}")
    return out or ["content differs (same counts)"]


def make_baseline(corpus: Path, bench_file: Path, strategy: str = "layout") -> dict:
    """Offline stand-in retrieval baseline (hash embedder, no vision) for CODE-regression gating only."""
    from documind.embedding import HashEmbedder, StubClipEmbedder
    from documind.evaluation.analysis import analyze
    from documind.evaluation.runner import run_query
    from documind.ingest.parsers import parse_corpus
    from documind.ingest.pipeline import build_index
    from documind.pipeline import DocuMind
    from documind.retrieval.retriever import Retriever

    docs = parse_corpus(corpus)
    te, ce = HashEmbedder(), StubClipEmbedder()
    ix = build_index(docs, strategy, te, ce, {})
    dm = DocuMind(ix, Retriever(ix, te, ce))
    qs = load_benchmark(bench_file)
    A = analyze([run_query(q, dm, 5, 30, False) for q in qs], qs, ix)
    o = A["overall"]
    return {"note": "offline stand-ins, --vision none; guards code regressions only", "fingerprint": fingerprint(bench_file),
            "overall": {k: {"mean": o[k]["mean"]} for k in ("hit", "complete", "doc_hit")},
            "by_type": {t: ({"n": v["n"], "hit": {"mean": v["hit"]["mean"]}} if "hit" in v else {"n": v["n"]}) for t, v in A["by_type"].items()}}