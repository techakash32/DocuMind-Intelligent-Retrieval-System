"""One test per failure label, on a tiny controlled index."""
import pytest
from PIL import Image

from documind.embedding import HashEmbedder
from documind.evaluation.benchmark import EvidenceResolver, Query
from documind.evaluation.taxonomy import LABELS, classify
from documind.index import HybridIndex
from documind.ingest.chunking import chunk_document
from documind.ingest.parsers import parse_markdown
from documind.ingest.vision import VisionResult

TXT_A = "The remote limit is 5 days per week."
TXT_B = "Meal allowance is 70 dollars per day."


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    d = tmp_path_factory.mktemp("w")
    Image.new("RGB", (40, 40), "white").save(d / "img.png")
    (d / "a.md").write_text(f"# A\n\n{TXT_A}\n\n# B\n\n{TXT_B}\n\n# C\n\nUnrelated filler about weather and clouds.\n", encoding="utf-8")
    (d / "g.md").write_text("# G\n\n![Revenue chart](img.png)\n", encoding="utf-8")
    docs = [parse_markdown(d / "a.md", d), parse_markdown(d / "g.md", d)]
    img_path = str((d / "img.png").resolve())
    vis_bad = {img_path: VisionResult(caption="chart", ocr_text="18.7\n16.4\n" + "Revenue by Region title " * 4 + "\nNA EMEA")}  # values detached from labels
    chunks = []
    for doc in docs:
        chunks += chunk_document(doc, "layout", vis_bad, HashEmbedder(), size=60)
    ix = HybridIndex.build(chunks, {x.doc_id: x.text for x in docs}, HashEmbedder())
    by = {c.chunk_id: c for c in ix.chunks}
    pick = lambda needle: next(c.chunk_id for c in ix.chunks if needle in c.text and c.modality == "text")
    return dict(ix=ix, by=by, res=EvidenceResolver(ix.docs), A=pick("remote limit"), B=pick("Meal allowance"),
                C=pick("weather"), IMG=next(c.chunk_id for c in ix.chunks if c.modality == "image"))


def item_a(): return {"doc": "a.md", "kind": "text", "quotes": [TXT_A]}
def item_b(): return {"doc": "a.md", "kind": "text", "quotes": [TXT_B]}
def item_img(): return {"doc": "g.md", "kind": "image", "image": "img.png", "needs": [["NA", "18.7"]]}


def run(world, evidence, answerable=True, ctx=(), cands=None, answer=None, abstained=False, cites=(), spec=None, stage="full", k=None):
    q = Query("q", "t", "question?", answerable, evidence, spec or {"kind": "groups", "groups": [["5"]]})
    ctx = [world[c] for c in ctx]
    rec = dict(stage=stage, abstained=abstained, answer=answer, citations=[world[c] for c in cites],
               context_ids=ctx, candidate_ids=[world[c] for c in (cands if cands is not None else [])] or ctx, abstain_reason="gate")
    return classify(rec, q, world["by"], world["ix"].chunks, world["res"])["label"]


def test_ok(world): assert run(world, [item_a()], ctx=["A"], answer="5 days [1]", cites=["A"]) == "ok"
def test_correct_abstention(world): assert run(world, [], answerable=False, ctx=["C"], abstained=True) == "correct_abstention"
def test_A1(world): assert run(world, [], answerable=False, ctx=["C"], answer="5 days [1]", cites=["C"]) == "A1_unsupported_answer"
def test_A2(world): assert run(world, [item_a()], ctx=["A"], abstained=True) == "A2_over_abstention"
def test_R1(world): assert run(world, [item_a()], ctx=["C"], answer="x", abstained=True) == "R1_missed_evidence"
def test_R5(world): assert run(world, [item_a()], ctx=["C"], cands=["C", "A"], abstained=True) == "R5_ranked_below_cutoff"
def test_R2_image_needed_but_only_text(world): assert run(world, [item_img()], ctx=["A", "B"], abstained=True) == "R2_wrong_modality"
def test_R3(world): assert run(world, [item_a(), item_b()], ctx=["A"], cands=["A", "C", "B"], abstained=True) == "R3_partial_retrieval"
def test_V1_vision_extraction(world): assert run(world, [item_img()], ctx=["IMG"], answer="I cannot tell which region [1]", cites=["IMG"], spec={"kind": "groups", "groups": [["EMEA"]]}) == "V1_vision_extraction_miss"
def test_G5(world): assert run(world, [item_a()], ctx=["A"], answer="5 days") == "G5_missing_citation"
def test_G4(world): assert run(world, [item_a()], ctx=["A", "C"], answer="5 days [2]", cites=["C"]) == "G4_wrong_citation"
def test_G1(world): assert run(world, [item_a()], ctx=["A"], answer="The limit is 99 days [1]", cites=["A"]) == "G1_hallucination"
def test_G2(world): assert run(world, [item_a()], ctx=["A"], answer="I am not sure of the limit [1]", cites=["A"]) == "G2_wrong_answer"
def test_G3(world): assert run(world, [item_a()], ctx=["A"], answer="Limit is 5 [1]", cites=["A"], spec={"kind": "groups", "groups": [["5"], ["weekly"]]}) == "G3_incomplete_answer"


def test_R4_evidence_fragmented_by_chunk_boundaries(tmp_path):
    (tmp_path / "f.md").write_text("# H\n\nFirst long paragraph about alpha beta gamma delta.\n\nSecond long paragraph about omega sigma tau.\n", encoding="utf-8")
    d = parse_markdown(tmp_path / "f.md", tmp_path)
    ch = chunk_document(d, "layout", {}, None, size=30)
    ix = HybridIndex.build(ch, {d.doc_id: d.text}, HashEmbedder())
    item = {"doc": "f.md", "kind": "text", "quotes": ["alpha beta gamma delta.", "omega sigma tau."]}  # needs both in one chunk
    q = Query("q", "t", "?", True, [item], {"kind": "groups", "groups": [["x"]]})
    ids = [c.chunk_id for c in ix.chunks]
    rec = dict(stage="retrieval", abstained=False, answer=None, citations=[], context_ids=ids[:1], candidate_ids=ids, abstain_reason="")
    out = classify(rec, q, {c.chunk_id: c for c in ix.chunks}, ix.chunks, EvidenceResolver(ix.docs))
    assert out["label"] == "R4_chunk_fragmented"


def test_every_label_has_a_test():
    covered = {"ok", "correct_abstention", "A1_unsupported_answer", "A2_over_abstention", "R1_missed_evidence", "R2_wrong_modality",
               "R3_partial_retrieval", "R4_chunk_fragmented", "R5_ranked_below_cutoff", "V1_vision_extraction_miss",
               "G1_hallucination", "G2_wrong_answer", "G3_incomplete_answer", "G4_wrong_citation", "G5_missing_citation"}
    assert covered == set(LABELS)
