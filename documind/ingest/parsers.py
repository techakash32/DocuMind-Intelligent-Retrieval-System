"""Layout-preserving parsers.

Every parser returns a :class:`ParsedDoc` made of typed blocks (heading, paragraph,
list, table, code, image) so downstream chunkers can respect structure. The old
parsers flattened everything to a string, which threw away exactly the signal a
layout-aware chunker needs.
"""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

from documind.schema import Block, ParsedDoc

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}
SUPPORTED_EXTS = {".md", ".markdown", ".docx", ".pdf"} | IMAGE_EXTS


def _doc_id(path: Path, root: Path | None) -> str:
    if root is not None:
        try:
            return path.resolve().relative_to(root.resolve()).as_posix()
        except ValueError:
            pass
    return path.name


# --------------------------------------------------------------------------- markdown
_IMG = re.compile(r'^!\[(?P<alt>[^\]]*)\]\((?P<src>[^)\s]+)(?:\s+"[^"]*")?\)\s*$')
_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_SEP_ROW = re.compile(r"^\|?[\s:|-]+\|?$")
_LIST = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+(.*)$")


def _clean_inline(s: str) -> str:
    s = re.sub(r"!\[([^\]]*)\]\([^)]*\)", r"\1", s)
    s = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", s)
    s = re.sub(r"(\*\*|__)(.*?)\1", r"\2", s)
    s = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"\1", s)
    s = s.replace("`", "")
    return s.strip()


def _norm_table_row(line: str) -> str:
    cells = [c.strip() for c in line.strip().strip("|").split("|")]
    return "| " + " | ".join(cells) + " |"


def parse_markdown(path: Path, root: Path | None = None) -> ParsedDoc:
    lines = path.read_text(encoding="utf-8").splitlines()
    blocks: list[Block] = []
    i, n = 0, len(lines)

    def starts_block(line: str) -> bool:
        s = line.strip()
        return (
            not s
            or s.startswith("```")
            or s.startswith("|")
            or bool(_HEADING.match(s))
            or bool(_IMG.match(s))
            or bool(_LIST.match(line))
        )

    while i < n:
        line = lines[i]
        s = line.strip()
        if not s:
            i += 1
            continue
        if s.startswith("```"):
            i += 1
            code = []
            while i < n and not lines[i].strip().startswith("```"):
                code.append(lines[i])
                i += 1
            i += 1
            if "".join(code).strip():
                blocks.append(Block("code", "\n".join(code).strip()))
            continue
        m = _HEADING.match(s)
        if m:
            blocks.append(Block("heading", _clean_inline(m.group(2)), level=len(m.group(1))))
            i += 1
            continue
        m = _IMG.match(s)
        if m:
            src = (path.parent / m.group("src")).resolve()
            blocks.append(
                Block("image", "", image_path=str(src), meta={"alt": _clean_inline(m.group("alt"))})
            )
            i += 1
            continue
        if s.startswith("|"):
            rows = []
            while i < n and lines[i].strip().startswith("|"):
                if not _SEP_ROW.match(lines[i].strip()):
                    rows.append(_norm_table_row(lines[i]))
                i += 1
            if rows:
                blocks.append(Block("table", "\n".join(rows)))
            continue
        if _LIST.match(line):
            items = []
            while i < n and _LIST.match(lines[i]):
                items.append(_clean_inline(_LIST.match(lines[i]).group(1)))
                i += 1
            blocks.append(Block("list", "\n".join(items)))
            continue
        para = []
        while i < n and not starts_block(lines[i]):
            para.append(lines[i].strip())
            i += 1
        if para:
            blocks.append(Block("paragraph", _clean_inline(" ".join(para))))
    return ParsedDoc(_doc_id(path, root), str(path), blocks).finalize()


# ------------------------------------------------------------------------------ docx
def parse_docx(path: Path, root: Path | None = None, image_dir: Path | None = None) -> ParsedDoc:
    """Paragraphs, headings (by style) and tables in document order. Embedded images are
    appended at the end because Word anchors them in runs, not in the block stream."""
    from docx import Document
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    doc = Document(str(path))
    blocks: list[Block] = []
    for child in doc.element.body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            p = Paragraph(child, doc)
            text = p.text.strip()
            if not text:
                continue
            style = (p.style.name or "") if p.style is not None else ""
            m = re.match(r"Heading (\d)", style)
            if m:
                blocks.append(Block("heading", text, level=int(m.group(1))))
            elif style == "Title":
                blocks.append(Block("heading", text, level=1))
            elif "List" in style:
                blocks.append(Block("list", text))
            else:
                blocks.append(Block("paragraph", text))
        elif tag == "tbl":
            t = Table(child, doc)
            rows = []
            for row in t.rows:
                cells = [c.text.strip().replace("\n", " ") for c in row.cells]
                if any(cells):
                    rows.append("| " + " | ".join(cells) + " |")
            if rows:
                blocks.append(Block("table", "\n".join(rows)))
    if image_dir is not None:
        image_dir.mkdir(parents=True, exist_ok=True)
        for k, rel in enumerate(r for r in doc.part.rels.values() if "image" in r.reltype):
            ext = Path(rel.target_ref).suffix or ".png"
            out = image_dir / f"{path.stem}_img{k}{ext}"
            out.write_bytes(rel.target_part.blob)
            blocks.append(Block("image", "", image_path=str(out.resolve()), meta={"alt": f"{path.stem} image {k + 1}"}))
    return ParsedDoc(_doc_id(path, root), str(path), blocks).finalize()


# ------------------------------------------------------------------------------- pdf
_CAPTION = re.compile(r"^(figure|fig\.|table|chart|screenshot)\s*\d+", re.I)


def parse_pdf(
    path: Path,
    root: Path | None = None,
    image_dir: Path | None = None,
    min_image_px: int = 120,
    render_scanned_pages: bool = True,
) -> ParsedDoc:
    """Layout-aware PDF parsing with PyMuPDF.

    * headings are detected by font size relative to the body font,
    * tables come from ``page.find_tables()`` and become table blocks,
    * embedded figures are extracted as image blocks, with the nearest
      "Figure N ..." line attached as their caption,
    * pages with no text layer (scans, slides exported as images) are rendered to
      an image so the vision model can read them.
    """
    import pymupdf

    pdf = pymupdf.open(str(path))
    image_dir = image_dir or path.parent / ".documind_images"
    image_dir.mkdir(parents=True, exist_ok=True)

    sizes: Counter = Counter()
    for page in pdf:
        for b in page.get_text("dict")["blocks"]:
            if b.get("type") == 0:
                for line in b["lines"]:
                    for sp in line["spans"]:
                        sizes[round(sp["size"])] += len(sp["text"].strip())
    body = sizes.most_common(1)[0][0] if sizes else 10

    blocks: list[Block] = []
    for pno, page in enumerate(pdf, start=1):
        items: list[tuple[float, float, Block]] = []
        table_rects = []
        try:
            for t in page.find_tables().tables:
                rows = [
                    "| " + " | ".join((c or "").strip().replace("\n", " ") for c in row) + " |"
                    for row in t.extract()
                ]
                if rows:
                    table_rects.append(pymupdf.Rect(t.bbox))
                    items.append((t.bbox[1], t.bbox[0], Block("table", "\n".join(rows), page=pno)))
        except Exception:  # table detection is best-effort
            pass

        n_chars = 0
        for k, b in enumerate(page.get_text("dict")["blocks"]):
            if b.get("type") == 0:
                rect = pymupdf.Rect(b["bbox"])
                if rect.get_area() and any(
                    (rect & tr).get_area() > 0.5 * rect.get_area() for tr in table_rects
                ):
                    continue
                lines = [" ".join(sp["text"] for sp in ln["spans"]).strip() for ln in b["lines"]]
                text = " ".join(x for x in lines if x).strip()
                if not text:
                    continue
                n_chars += len(text)
                mx = max(sp["size"] for ln in b["lines"] for sp in ln["spans"])
                is_h = mx >= body * 1.15 and len(text) < 150 and len(b["lines"]) <= 2
                level = 1 if mx >= body * 1.6 else 2 if mx >= body * 1.3 else 3
                items.append((b["bbox"][1], b["bbox"][0], Block("heading" if is_h else "paragraph", text, page=pno, level=level if is_h else 0)))
            elif b.get("type") == 1 and min(b.get("width", 0), b.get("height", 0)) >= min_image_px:
                out = image_dir / f"{path.stem}_p{pno}_{k}.{b.get('ext', 'png')}"
                out.write_bytes(b["image"])
                items.append((b["bbox"][1], b["bbox"][0], Block("image", "", page=pno, image_path=str(out.resolve()), meta={"alt": ""})))

        items.sort(key=lambda t: (round(t[0] / 4), t[1]))
        page_blocks = [it[2] for it in items]
        for j, blk in enumerate(page_blocks):  # attach captions to figures
            if blk.type == "image":
                for nb in (page_blocks[j + 1 : j + 2] + page_blocks[max(0, j - 1) : j]):
                    if nb.type == "paragraph" and _CAPTION.match(nb.text):
                        blk.meta["alt"] = nb.text[:300]
                        break
        if n_chars < 20 and render_scanned_pages and not any(b.type == "image" for b in page_blocks):
            out = image_dir / f"{path.stem}_page{pno}.png"
            page.get_pixmap(dpi=150).save(str(out))
            page_blocks.append(Block("image", "", page=pno, image_path=str(out.resolve()), meta={"alt": f"{path.stem} page {pno} (rendered)"}))
        blocks.extend(page_blocks)
    return ParsedDoc(_doc_id(path, root), str(path), blocks).finalize()


# ----------------------------------------------------------------------------- image
def parse_image(path: Path, root: Path | None = None) -> ParsedDoc:
    alt = re.sub(r"[_\-]+", " ", path.stem)
    return ParsedDoc(
        _doc_id(path, root), str(path), [Block("image", "", image_path=str(path.resolve()), meta={"alt": alt})]
    ).finalize()


# --------------------------------------------------------------------------- dispatch
def discover_files(path: Path) -> list[Path]:
    if path.is_file():
        return [path] if path.suffix.lower() in SUPPORTED_EXTS else []
    return sorted(
        p
        for p in path.rglob("*")
        if p.is_file()
        and p.suffix.lower() in SUPPORTED_EXTS
        and ".documind_images" not in p.parts
    )


def parse_file(path: Path, root: Path | None = None, image_dir: Path | None = None) -> ParsedDoc:
    ext = path.suffix.lower()
    if ext in {".md", ".markdown"}:
        return parse_markdown(path, root)
    if ext == ".docx":
        return parse_docx(path, root, image_dir)
    if ext == ".pdf":
        return parse_pdf(path, root, image_dir)
    if ext in IMAGE_EXTS:
        return parse_image(path, root)
    raise ValueError(f"Unsupported file type: {path}")


def parse_corpus(path: Path, image_dir: Path | None = None) -> list[ParsedDoc]:
    """Parse a file or directory. Standalone images that a markdown file already embeds
    are not ingested twice."""
    root = path if path.is_dir() else path.parent
    files = discover_files(path)
    docs: list[ParsedDoc] = []
    for f in files:
        try:
            docs.append(parse_file(f, root, image_dir))
        except Exception as exc:  # noqa: BLE001
            print(f"  [skip] {f.name}: failed to parse ({exc})")
    embedded = {b.image_path for d in docs for b in d.blocks if b.type == "image" and d.path.lower().endswith((".md", ".markdown"))}
    return [
        d
        for d in docs
        if not (Path(d.path).suffix.lower() in IMAGE_EXTS and str(Path(d.path).resolve()) in embedded)
    ]
