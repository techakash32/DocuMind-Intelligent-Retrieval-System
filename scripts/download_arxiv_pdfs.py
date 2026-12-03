import json
import ast
from pathlib import Path
import requests

# ==============================
# Configuration
# ==============================
JSON_FILE = "arxivData.json"      #Change to your JSON filename
DOCS_DIR = Path("data/arxiv_pdfs")
DOCS_DIR.mkdir(parents=True, exist_ok=True)

MAX_DOWNLOADS = 100

# AI / ML / NLP / CV tags
TARGET_TAGS = {
    "cs.AI",
    "cs.CL",
    "cs.CV",
    "cs.LG",
    "cs.NE",
    "cs.IR",
    "cs.RO",
    "cs.SE",
    "cs.HC",
    "cs.CR",
    "cs.DC",
    "cs.DB",
    "cs.SI",
    "cs.MM",
    "cs.CY",
    "cs.AR",
    "cs.ET",
    "cs.MA",
    "cs.GT",
    "stat.ML",
    "stat.AP",
    "eess.IV",
    "eess.AS",
    "math.OC"
}

# ==============================

with open(JSON_FILE, "r", encoding="utf-8") as f:
    papers = json.load(f)

downloaded = 0
skipped = 0
failed = 0

print(f"Dataset contains {len(papers):,} papers")
print(f"Downloading first {MAX_DOWNLOADS} matching papers...\n")

for paper in papers:

    if downloaded >= MAX_DOWNLOADS:
        break

    # -------------------------
    # Parse tags
    # -------------------------
    try:
        tags = ast.literal_eval(paper["tag"])
    except Exception:
        continue

    paper_tags = {t["term"] for t in tags}

    if not paper_tags.intersection(TARGET_TAGS):
        continue

    # -------------------------
    # Parse PDF URL
    # -------------------------
    try:
        links = ast.literal_eval(paper["link"])
    except Exception:
        continue

    pdf_url = None

    for link in links:
        if (
            link.get("title") == "pdf"
            or link.get("type") == "application/pdf"
        ):
            pdf_url = link["href"]
            break

    if pdf_url is None:
        continue

    if pdf_url.startswith("http://"):
        pdf_url = pdf_url.replace("http://", "https://")

    if not pdf_url.endswith(".pdf"):
        pdf_url += ".pdf"

    output_file = DOCS_DIR / f"{paper['id']}.pdf"

    if output_file.exists():
        skipped += 1
        continue

    try:
        response = requests.get(pdf_url, timeout=60)

        if response.status_code == 200:
            with open(output_file, "wb") as f:
                f.write(response.content)

            downloaded += 1

            print(
                f"[{downloaded:03d}/{MAX_DOWNLOADS}] "
                f"{paper['id']} "
                f"{paper['title'][:70]}"
            )

        else:
            failed += 1

    except Exception:
        failed += 1

print("\n========== Finished ==========")
print(f"Downloaded : {downloaded}")
print(f"Skipped    : {skipped}")
print(f"Failed     : {failed}")
print(f"Saved to   : {DOCS_DIR.resolve()}")