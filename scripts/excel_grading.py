"""Grade the blind judge sheet in Excel WITHOUT risking the sealed sheet.

Excel rewrites CSV files (quotes, line breaks, number formats), which breaks `judge-kappa`'s digest check. So you never
open human_sheet.csv in Excel. Instead:

    python scripts\\excel_grading.py export   reports\\test_real\\judge\\human_sheet.csv   # writes grading_view.csv next to it
    (open grading_view.csv in Excel, fill the last two columns, save as CSV, CLOSE Excel)
    python scripts\\excel_grading.py import   reports\\test_real\\judge\\human_sheet.csv   # copies ONLY your two label columns back

`import` reads nothing but row_id + the two label columns from the Excel file, validates every label, and writes them into
human_sheet.csv with the frozen columns copied through byte-for-byte as parsed. It never reads the judge's labels.
Labels (lowercase): human_answer = correct | partial | wrong ; human_citations = supported | unsupported | none
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

ANS = {"correct", "partial", "wrong"}
CIT = {"supported", "unsupported", "none"}
VIEW = "grading_view.csv"
FROZEN = ("row_id", "question", "reference", "answer", "cited_passages")


def read_csv(path: Path) -> tuple[list[str], list[dict]]:
    for enc in ("utf-8-sig", "cp1252"):  # Excel may save as UTF-8 with BOM or as the Windows code page
        try:
            with path.open(encoding=enc, newline="") as f:
                r = csv.DictReader(f)
                return [h.strip() for h in (r.fieldnames or [])], list(r)
        except UnicodeDecodeError:
            continue
    raise SystemExit(f"cannot decode {path}")


def write_csv(path: Path, fields: list[str], rows: list[dict], encoding: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding=encoding, newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


A_SHORT = {"c": "correct", "p": "partial", "w": "wrong"}
C_SHORT = {"s": "supported", "u": "unsupported", "n": "none"}


def norm(a: str, c: str) -> tuple[str, str]:
    """Accepts full words, single letters, or a two-letter code like `cs` in the answer column when it agrees with the citations entry."""
    a, c = a.strip().lower(), c.strip().lower()
    c = C_SHORT.get(c, c)
    if len(a) == 2 and a[0] in A_SHORT and a[1] in C_SHORT and C_SHORT[a[1]] == c:
        a = a[0]
    return A_SHORT.get(a, a), c


def export(sheet: Path) -> int:
    fields, rows = read_csv(sheet)
    view = sheet.with_name(VIEW)
    write_csv(view, fields, rows, "utf-8-sig")  # BOM so Excel opens it as UTF-8
    done = sum(1 for r in rows if r["human_answer"].strip() and r["human_citations"].strip())
    print(f"wrote {view}  ({done}/{len(rows)} rows already graded). Open it in Excel, fill the last two columns, save as CSV, close Excel.")
    return 0


def import_(sheet: Path) -> int:
    view = sheet.with_name(VIEW)
    if not view.exists():
        print(f"{view} not found; run `export` first")
        return 2
    fields, rows = read_csv(sheet)
    vfields, vrows = read_csv(view)
    if not {"row_id", "human_answer", "human_citations"} <= set(vfields):
        print("the Excel file is missing row_id / human_answer / human_citations columns")
        return 2
    labels = {r["row_id"].strip(): norm(r["human_answer"], r["human_citations"]) for r in vrows if r["row_id"].strip()}
    ids = [r["row_id"] for r in rows]
    if set(labels) != set(ids):
        print(f"row ids differ: missing in Excel {sorted(set(ids) - set(labels))[:5]}, unknown in Excel {sorted(set(labels) - set(ids))[:5]}")
        return 2
    bad = [(i, a, c) for i, (a, c) in labels.items() if a not in ANS or c not in CIT]
    if bad:
        print(f"{len(bad)} row(s) have a missing or invalid label (showing up to 10):")
        for i, a, c in bad[:10]:
            print(f"  {i}: human_answer={a!r} human_citations={c!r}")
        print("fix them in Excel (exact lowercase words), save as CSV, close Excel, and run import again. Nothing was written.")
        return 1
    for r in rows:
        r["human_answer"], r["human_citations"] = labels[r["row_id"]]
        for c in FROZEN:  # git (core.autocrlf=true) rewrites the line breaks INSIDE quoted cells to CRLF; the export used LF
            r[c] = r[c].replace("\r\n", "\n")
    from collections import Counter
    print("answer counts   :", dict(Counter(a for a, _ in labels.values())))
    print("citation counts :", dict(Counter(c for _, c in labels.values())))
    write_csv(sheet, fields, rows, "utf-8")
    man = sheet.with_name("sheet_manifest.json")
    if man.exists():
        import hashlib
        import json

        d = hashlib.sha256(json.dumps([[r[c] for c in FROZEN] for r in rows], ensure_ascii=False).encode("utf-8")).hexdigest()
        ok = d == json.loads(man.read_text(encoding="utf-8")).get("sheet_sha256")
        print("frozen columns match the original export:", "YES" if ok else "NO -- do not run judge-kappa; send me this message")
    print(f"imported {len(rows)} graded rows into {sheet}. Next: python -m documind eval judge-kappa --run reports\\test_real")
    return 0


def main(argv: list[str]) -> int:
    if len(argv) != 3 or argv[1] not in ("export", "import"):
        print(__doc__)
        return 2
    sheet = Path(argv[2])
    return export(sheet) if argv[1] == "export" else import_(sheet)


if __name__ == "__main__":
    sys.exit(main(sys.argv))