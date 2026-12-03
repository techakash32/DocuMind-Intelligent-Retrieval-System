"""Fail CI if retrieval quality drops against a checked-in baseline.

usage: python scripts/check_regression.py baselines/offline_main.json reports/ci_main/analysis.json [--max-drop 0.03]
The comparison metrics are deterministic offline stand-ins in CI, so this guards *code* regressions (parsers, chunkers,
fusion, BM25, labels), not model quality. Model quality is tracked in results/ from real runs.
"""
import argparse
import json
import sys


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("baseline"); ap.add_argument("current"); ap.add_argument("--max-drop", type=float, default=0.03)
    ap.add_argument("--benchmark", help="the benchmark file the CURRENT run used; its SHA-256 must equal the baseline's fingerprint")
    a = ap.parse_args()
    base = json.load(open(a.baseline, encoding="utf-8"))
    if a.benchmark:
        import hashlib

        fp = base.get("fingerprint")
        if not fp:
            print(f"REFUSING: {a.baseline} has no composition fingerprint; regenerate it with `python -m documind bench revalidate-baselines`")
            return 2
        sha = hashlib.sha256(open(a.benchmark, "rb").read().replace(b"\r\n", b"\n")).hexdigest()  # same CRLF-insensitive hash as baselines.fingerprint
        if sha != fp["sha256"]:
            print(f"REFUSING: the baseline was measured on a DIFFERENT benchmark composition ({fp['n']} queries, sha {fp['sha256'][:12]}) than {a.benchmark} (sha {sha[:12]}); "
                  "its numbers are not comparable. Regenerate with `bench revalidate-baselines`.")
            return 2
    full = json.load(open(a.current, encoding="utf-8"))
    cur = full["overall"]
    bad = []
    for k in ("hit", "complete", "doc_hit"):
        b, c = base["overall"][k]["mean"], cur[k]["mean"]
        print(f"{k:10s} baseline {100 * b:5.1f}%  current {100 * c:5.1f}%  delta {100 * (c - b):+.1f} pts")
        if b - c > a.max_drop:
            bad.append(k)
    for t, bt in base["by_type"].items():  # per-type drops are warnings only: n per type is small
        ct = full["by_type"].get(t)
        if ct and "hit" in bt and bt["hit"]["mean"] - ct["hit"]["mean"] > a.max_drop:
            print(f"  warning: {t} hit dropped {100 * (bt['hit']['mean'] - ct['hit']['mean']):.1f} pts (n={bt['n']})")
    if bad:
        print(f"REGRESSION (> {100 * a.max_drop:.0f} pts): {bad}")
        return 1
    print("no regression")
    return 0


if __name__ == "__main__":
    sys.exit(main())