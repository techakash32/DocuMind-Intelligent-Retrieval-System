"""CI gate: fail if the pre-registration integrity is violated. A report cannot be regenerated in a clean checkout with a stale seal.

usage: python scripts/check_seal.py   (no-op, exit 0, if bench/prereg.lock.json does not exist yet)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from documind.evaluation.report_build import integrity  # noqa: E402
from documind.evaluation.split import LEDGER_PATH  # noqa: E402


def main() -> int:
    seal = Path("bench/prereg.lock.json")
    if not seal.exists():
        print("no seal yet: nothing to enforce")
        return 0
    files = [Path("data/synth/benchmark.jsonl"), Path("data/synth/paraphrase_hard.jsonl")]
    r = integrity(Path("PHASE3_PREREG.md"), seal, Path("bench/split_v1.json"), files, LEDGER_PATH)
    for n in r["notes"]:
        print("note:", n)
    for p in r["problems"]:
        print("VIOLATION:", p)
    return 0 if r["valid"] else 1


if __name__ == "__main__":
    sys.exit(main())
