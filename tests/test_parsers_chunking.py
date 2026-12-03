from pathlib import Path

import pytest
from PIL import Image

from documind.embedding import HashEmbedder
from documind.ingest.chunking import chunk_document
from documind.ingest.parsers import parse_markdown, parse_corpus

MD = """# Catalog

Intro paragraph. It has two sentences.

## Specs

| Model | Battery (h) |
|---|---|
| Aurora X200 | 14 |
| Aurora S60 | 20 |

![Figure 1. A chart](figs/c.png)

- item one
- item two

Employees may work remotely up to 3 days per week. Second sentence here.
"""


@pytest.fixture
def md(tmp_path):
    (tmp_path / "figs").mkdir()
    Image.new("RGB", (50, 50), "white").save(tmp_path / "figs" / "c.png")
    p = tmp_path / "a.md"
    p.write_text(MD, encoding="utf-8")
    return p


def test_markdown_blocks_and_offsets(md):
    d = parse_markdown(md, md.parent)
    assert [b.type for b in d.blocks] == ["heading", "paragraph", "heading", "table", "image", "list", "paragraph"]
    assert all(d.text[b.start:b.end] == b.text for b in d.blocks)
    table = d.blocks[3]
    assert table.text.splitlines()[0] == "| Model | Battery (h) |"
    assert "---" not in table.text  # separator row dropped
    assert d.blocks[4].meta["alt"] == "Figure 1. A chart"
    assert d.blocks[5].text == "item one\nitem two"


def test_chunk_spans_are_inside_document(md):
    d = parse_markdown(md, md.parent)
    for strat in ("fixed", "semantic", "layout"):
        for c in chunk_document(d, strat, {}, HashEmbedder(), size=100, overlap=15):
            for s, e in c.spans + c.context_spans:
                assert 0 <= s < e <= len(d.text)


def test_only_layout_covers_table_row_with_its_header(md):
    d = parse_markdown(md, md.parent)
    row, hdr = "| Aurora S60 | 20 |", "| Model | Battery (h) |"
    rs, hs = d.text.find(row), d.text.find(hdr)
    ok = {}
    for strat in ("fixed", "layout"):
        chunks = chunk_document(d, strat, {}, HashEmbedder(), size=60, overlap=10)
        ok[strat] = any(c.covers((rs, rs + len(row))) and c.covers((hs, hs + len(hdr))) for c in chunks)
    assert ok["layout"] and not ok["fixed"]


def test_layout_repeats_header_when_splitting_long_table(tmp_path):
    rows = "\n".join(f"| Item {i} | {i} |" for i in range(40))
    p = tmp_path / "t.md"
    p.write_text(f"# T\n\n| Name | Val |\n|---|---|\n{rows}\n", encoding="utf-8")
    d = parse_markdown(p, tmp_path)
    chunks = chunk_document(d, "layout", {}, None, size=200)
    assert len(chunks) > 1
    assert all("| Name | Val |" in c.text for c in chunks)


def test_image_chunks_identical_across_strategies(md):
    d = parse_markdown(md, md.parent)
    for strat in ("fixed", "semantic", "layout"):
        imgs = [c for c in chunk_document(d, strat, {}, HashEmbedder()) if c.modality == "image"]
        assert len(imgs) == 1 and imgs[0].image_id == "c.png" and "Figure 1" in imgs[0].text


def test_docx_parser(tmp_path):
    from docx import Document

    doc = Document()
    doc.add_heading("Handbook", 1)
    doc.add_paragraph("Passwords rotate every 90 days.")
    t = doc.add_table(rows=2, cols=2)
    t.cell(0, 0).text, t.cell(0, 1).text, t.cell(1, 0).text, t.cell(1, 1).text = "A", "B", "1", "2"
    p = tmp_path / "h.docx"
    doc.save(p)
    from documind.ingest.parsers import parse_docx

    d = parse_docx(p, tmp_path)
    assert [b.type for b in d.blocks] == ["heading", "paragraph", "table"]
    assert d.blocks[2].text == "| A | B |\n| 1 | 2 |"


def test_pdf_parser_heading_figure_caption_and_scan(tmp_path):
    pymupdf = pytest.importorskip("pymupdf")
    Image.new("RGB", (300, 200), "blue").save(tmp_path / "f.png")
    pdf = pymupdf.open()
    pg = pdf.new_page()
    pg.insert_text((72, 80), "Network Security Handbook", fontsize=24)
    pg.insert_text((72, 120), "Passwords must be rotated every 90 days by all staff members.", fontsize=11)
    pg.insert_image(pymupdf.Rect(72, 170, 372, 370), filename=str(tmp_path / "f.png"))
    pg.insert_text((72, 390), "Figure 1. Quarterly totals", fontsize=10)
    pdf.save(tmp_path / "t.pdf")
    from documind.ingest.parsers import parse_pdf

    d = parse_pdf(tmp_path / "t.pdf", tmp_path, tmp_path / "imgs")
    assert d.blocks[0].type == "heading" and "Security" in d.blocks[0].text
    img = next(b for b in d.blocks if b.type == "image")
    assert img.meta["alt"].startswith("Figure 1") and Path(img.image_path).exists()


def test_corpus_does_not_double_ingest_embedded_images(md):
    docs = parse_corpus(md.parent)
    assert [Path(d.path).name for d in docs] == ["a.md"]


def test_pixel_only_mode_leaks_no_document_text_into_image_chunks(md):
    """Regression: layout chunking used to prefix image chunks with their heading path, so a
    'pixel-only' index could still be found by BM25."""
    d = parse_markdown(md, md.parent)
    normal = [c for c in chunk_document(d, "layout", {}, None, use_alt=True) if c.modality == "image"][0]
    pixel = [c for c in chunk_document(d, "layout", {}, None, use_alt=False) if c.modality == "image"][0]
    assert "Specs" in normal.text and "Figure 1" in normal.text
    assert pixel.text == "image" and pixel.section == "" and pixel.context_spans == []
