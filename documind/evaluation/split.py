"""Frozen dev/test split + test-set spending ledger.

The split is seeded, stratified by (query type, anchor presence), and bound to the SHA-256 of the benchmark
files it was drawn from. Loading with a split verifies those hashes, so a benchmark edited after the freeze
is detected instead of silently re-scored. Every command that touches the test split appends to a ledger, so
"the test set was touched exactly once" is a checkable statement rather than a promise.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import random
import subprocess
from pathlib import Path

from documind.evaluation.benchmark import Query, load_benchmark

SPLIT_PATH = Path("bench/split_v1.json")
LEDGER_PATH = Path("bench/test_runs.jsonl")


class SplitError(RuntimeError):
    pass


def sha256_file(p: Path) -> str:
    """SHA-256 of a TEXT file with line endings normalised to LF, so the same content hashes identically on Windows (CRLF), Linux and after git autocrlf."""
    return hashlib.sha256(Path(p).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _canonical_hash(doc: dict) -> str:
    return hashlib.sha256(json.dumps({k: doc[k] for k in ("version", "seed", "dev_frac", "benchmark_files", "assignment")}, sort_keys=True).encode()).hexdigest()


def anchored(q: Query) -> bool:
    return bool(q.meta.get("anchors"))


def freeze_split(files: list[Path], out: Path = SPLIT_PATH, seed: int = 42, dev_frac: float = 0.6) -> dict:
    qs: list[Query] = []
    for f in files:
        qs += load_benchmark(Path(f))
    strata: dict[tuple, list[Query]] = {}
    for q in qs:
        strata.setdefault((q.type, anchored(q)), []).append(q)
    rng = random.Random(seed)
    assign: dict[str, str] = {}
    for key in sorted(strata, key=str):
        members = sorted(strata[key], key=lambda q: q.qid)
        rng.shuffle(members)
        n_dev = round(dev_frac * len(members))
        if len(members) >= 2:
            n_dev = min(max(n_dev, 1), len(members) - 1)  # never leave a stratum empty on either side
        for i, q in enumerate(members):
            assign[q.qid] = "dev" if i < n_dev else "test"
    doc = {"version": 1, "seed": seed, "dev_frac": dev_frac,
           "benchmark_files": {Path(f).name: sha256_file(Path(f)) for f in files}, "assignment": dict(sorted(assign.items()))}
    doc["split_hash"] = _canonical_hash(doc)
    doc["counts"] = {s: sum(v == s for v in assign.values()) for s in ("dev", "test")}
    doc["counts_by_type"] = {t: {s: sum(1 for q in qs if q.type == t and assign[q.qid] == s) for s in ("dev", "test")} for t in sorted({q.type for q in qs})}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    return doc


def load_split(path: Path = SPLIT_PATH) -> dict:
    if not Path(path).exists():
        raise SplitError(f"{path} not found. Freeze first: python -m documind bench split")
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    if _canonical_hash(doc) != doc["split_hash"]:
        raise SplitError(f"{path} was edited after it was frozen (hash mismatch)")
    return doc


def load_with_split(files: list[Path], split_path: Path = SPLIT_PATH) -> list[Query]:
    """Load benchmark files and overwrite each query's split from the frozen file. Verifies file hashes."""
    doc = load_split(split_path)
    qs: list[Query] = []
    for f in files:
        f = Path(f)
        want = doc["benchmark_files"].get(f.name)
        if want is None:
            raise SplitError(f"{f.name} was not part of the frozen split")
        if sha256_file(f) != want:
            raise SplitError(f"{f.name} changed since the split was frozen; regenerate and re-freeze (this voids any pre-registration)")
        qs += load_benchmark(f)
    for q in qs:
        q.split = doc["assignment"][q.qid]
    return qs


# ---------------------------------------------------------------------------------- ledger
def log_test_touch(command: str, out: str, n_queries: int, full: bool, path: Path = LEDGER_PATH, exploratory: bool = False) -> None:
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception:  # noqa: BLE001
        commit = ""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"ts": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"), "command": command,
                            "out": str(out), "n_queries": n_queries, "full": full, "git_commit": commit, **({"exploratory": True} if exploratory else {})}) + "\n")


def read_ledger(path: Path = LEDGER_PATH) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()] if Path(path).exists() else []


def test_pass_refusal(out: Path, ledger: list[dict], resuming: bool) -> str | None:
    """Why `eval run --split test` must REFUSE, or None. A fresh pass needs an empty ledger. Resuming an interrupted pass (same --out, traces present) is the only
    exception, and only while that pass is the single ledger entry. A second touch is refused, not merely labelled: --exploratory is the explicit override."""
    if not ledger:
        return None
    if resuming and len(ledger) == 1 and ledger[0]["command"] == "eval run" and Path(ledger[0]["out"]) == Path(out):
        return None
    last = ledger[-1]
    return (f"the test split has already been touched {len(ledger)} time(s) (last: `{last['command']}` -> {last['out']} at {last['ts']}). The pre-registration allows ONE test pass; "
            "this run would be a second touch. Refusing. If you really mean it, re-run with --exploratory: it is then recorded and every result built from it is labelled EXPLORATORY.")


def final_test_runs(ledger: list[dict]) -> list[dict]:
    """The pre-registered confirmatory pass is a FULL `eval run` on the test split."""
    return [e for e in ledger if e["command"] == "eval run" and e["full"]]


# ------------------------------------------------------------------------------- git blob gate
def git_blob_hash(path: Path) -> str | None:
    """`git hash-object`: the blob id git would store for this file's content (works outside a repo too)."""
    try:
        path = Path(path).resolve()
        r = subprocess.run(["git", "hash-object", path.name], capture_output=True, text=True, timeout=10, cwd=path.parent)
        return r.stdout.strip() or None if r.returncode == 0 else None
    except Exception:  # noqa: BLE001
        return None


def git_index_blob(path: Path) -> str | None:
    """Blob id of the COMMITTED/staged version (`git ls-files -s`); None if not in a repo or not tracked."""
    try:
        path = Path(path).resolve()  # run git where the FILE lives, not where the process happens to be
        r = subprocess.run(["git", "ls-files", "-s", path.name], capture_output=True, text=True, timeout=10, cwd=path.parent)
        parts = r.stdout.split()
        return parts[1] if r.returncode == 0 and len(parts) >= 2 else None
    except Exception:  # noqa: BLE001
        return None