"""Grade the blind judge sheet in the terminal (an alternative to editing the CSV in Excel).

It shows each row's question, reference, answer and cited passages, asks for YOUR two labels, and writes ONLY the
`human_answer` and `human_citations` columns. The frozen columns are copied through untouched, so `judge-kappa`'s
digest check still passes. It never reads the judge's labels. Progress is saved after every row; re-run to resume.

    python scripts/grade_sheet.py reports\\test_real\\judge\\human_sheet.csv

Type two letters per row, e.g. `cs`.  Keys:  answer  c=correct  p=partial  w=wrong      citations  s=supported  u=unsupported  n=none
       b=go back one row   q=save and quit        (Enter on a row you have already graded keeps its labels)
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

ANS = {"c": "correct", "p": "partial", "w": "wrong"}
CIT = {"s": "supported", "u": "unsupported", "n": "none"}
FROZEN = ("row_id", "question", "reference", "answer", "cited_passages")


def read(path: Path) -> tuple[list[str], list[dict]]:
    with path.open(encoding="utf-8", newline="") as f:
        r = csv.DictReader(f)
        return list(r.fieldnames or []), list(r)


def write(path: Path, fields: list[str], rows: list[dict]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def ask(prompt: str, options: dict[str, str], current: str) -> str | None:
    """Returns the label, '' to keep the current one, or None for back/quit handled by the caller via exceptions."""
    keys = "/".join(options)
    while True:
        raw = input(f"{prompt} [{keys}] (b back, q quit){' (kept: ' + current + ')' if current else ''}: ").strip().lower()
        if raw in options:
            return options[raw]
        if raw == "" and current:
            return current
        if raw in ("b", "q"):
            raise KeyboardInterrupt(raw)
        print("  not valid, try again")


def ask_both(cur_a: str, cur_c: str) -> tuple[str, str]:
    """One prompt, two letters: answer then citations, e.g. `cs` = correct + supported, `wn` = wrong + none."""
    while True:
        kept = f" (kept: {cur_a}/{cur_c})" if cur_a and cur_c else ""
        raw = input(f"labels [answer c/p/w + citations s/u/n, e.g. cs] (b back, q quit){kept}: ").strip().lower()
        if raw in ("b", "q"):
            raise KeyboardInterrupt(raw)
        if raw == "" and cur_a and cur_c:
            return cur_a, cur_c
        if len(raw) == 2 and raw[0] in ANS and raw[1] in CIT:
            return ANS[raw[0]], CIT[raw[1]]
        print("  type two letters, e.g. cs  (c/p/w then s/u/n)")


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__)
        return 2
    path = Path(argv[1])
    fields, rows = read(path)
    need = set(FROZEN) | {"human_answer", "human_citations"}
    if not need <= set(fields):
        print(f"{path} does not look like the judge sheet (missing {sorted(need - set(fields))})")
        return 2
    i = next((k for k, r in enumerate(rows) if not (r["human_answer"].strip() and r["human_citations"].strip())), len(rows))
    while i < len(rows):
        r = rows[i]
        print("\n" + "=" * 78)
        print(f"row {r['row_id']}  ({i + 1}/{len(rows)})")
        print(f"QUESTION : {r['question']}")
        print(f"REFERENCE: {r['reference']}")
        print(f"ANSWER   : {r['answer'].strip()}")
        print("CITED PASSAGES:\n" + r["cited_passages"])
        print("-" * 78)
        try:
            r["human_answer"], r["human_citations"] = ask_both(r["human_answer"].strip().lower(), r["human_citations"].strip().lower())
        except EOFError:
            break
        except KeyboardInterrupt as e:
            if str(e) == "q":
                break
            i = max(0, i - 1)
            continue
        write(path, fields, rows)
        i += 1
    write(path, fields, rows)
    done = sum(1 for r in rows if r["human_answer"].strip() and r["human_citations"].strip())
    print(f"\nsaved. {done}/{len(rows)} rows graded.")
    if done == len(rows):
        print("all graded. Next: python -m documind eval judge-kappa --run reports\\test_real")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))