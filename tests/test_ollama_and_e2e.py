import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
from PIL import Image

from documind.evaluation.benchmark import load_benchmark, summarize, validate_benchmark
from documind.evaluation.synth import generate
from documind.ingest.parsers import parse_corpus
from documind.ingest.vision import OllamaVision, parse_vision_json
from documind.llm import OllamaClient


class _Fake(BaseHTTPRequestHandler):
    seen: list = []
    reject_think = False

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _Fake.seen.append(body)
        if "think" in body and _Fake.reject_think:
            self.send_response(400); self.end_headers(); self.wfile.write(b'{"error":"does not support thinking"}'); return
        content = '<think>hidden</think>{"caption": "bar chart", "visible_text": ["NA 18.7", "EMEA 16.4"]}' if body.get("messages", [{}])[-1].get("images") else "<think>x</think>Answer [1]"
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
        self.wfile.write(json.dumps({"message": {"content": content}}).encode())

    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(json.dumps({"models": [{"name": "qwen2.5:7b"}]}).encode())

    def log_message(self, *a): pass


@pytest.fixture()
def server():
    _Fake.seen, _Fake.reject_think = [], False
    s = HTTPServer(("127.0.0.1", 0), _Fake)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{s.server_port}"
    s.shutdown()


def test_chat_payload_and_think_stripping(server):
    c = OllamaClient(server)
    out = c.chat("qwen2.5:7b", [{"role": "user", "content": "hi"}], num_ctx=8192)
    assert out == "Answer [1]"
    p = _Fake.seen[0]
    assert p["stream"] is False and p["options"]["temperature"] == 0.0 and p["options"]["num_ctx"] == 8192 and "think" not in p


def test_think_flag_retries_without_it_when_rejected(server):
    _Fake.reject_think = True
    OllamaClient(server).chat("qwen2.5:7b", [{"role": "user", "content": "hi"}], think=False)
    assert "think" in _Fake.seen[0] and "think" not in _Fake.seen[1]


def test_vision_backend_sends_image_and_parses_json(server, tmp_path):
    Image.new("RGB", (64, 64), "white").save(tmp_path / "i.png")
    v = OllamaVision(OllamaClient(server), "qwen3.5:4b").describe(str(tmp_path / "i.png"))
    assert v.caption == "bar chart" and "NA 18.7" in v.ocr_text and "EMEA 16.4" in v.ocr_text
    assert _Fake.seen[0]["messages"][-1]["images"] and _Fake.seen[0]["think"] is False


def test_vision_json_tolerates_prose_and_garbage():
    assert parse_vision_json('Sure! ```json\n{"caption":"c","visible_text":"t"}\n```').ocr_text == "t"
    assert parse_vision_json("just words").caption == "just words"


def test_list_models(server):
    assert OllamaClient(server).list_models() == ["qwen2.5:7b"]


# ----------------------------------------------------------------- benchmark + end to end
@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    d = tmp_path_factory.mktemp("synth")
    generate(d, seed=7)
    return d


def test_benchmark_shape_and_validity(synth):
    qs = load_benchmark(synth / "benchmark.jsonl")
    s = summarize(qs)
    assert s["n"] == 200 and s["answerable"] == 180
    assert s["by_type"] == {"factoid_text": 40, "exact_id": 20, "table_lookup": 20, "multi_doc": 25, "visual_chart": 25,
                            "visual_screenshot": 20, "adversarial_version": 15, "ambiguous": 15, "unanswerable": 20}
    docs = parse_corpus(synth / "corpus")
    probs = validate_benchmark(qs, {d.doc_id: d.text for d in docs}, {Path(b.image_path).name for d in docs for b in d.blocks if b.type == "image"})
    assert probs == []


def test_benchmark_is_deterministic(tmp_path):
    generate(tmp_path / "a", seed=3); generate(tmp_path / "b", seed=3)
    assert (tmp_path / "a" / "benchmark.jsonl").read_text() == (tmp_path / "b" / "benchmark.jsonl").read_text()


def test_visual_answers_are_absent_from_their_evidence_document(synth):
    """A visually-dependent question must not be answerable from the text of the document that
    holds the image, otherwise the benchmark would not measure vision at all."""
    import re

    docs = {d.doc_id: d.text for d in parse_corpus(synth / "corpus")}
    qs = [q for q in load_benchmark(synth / "benchmark.jsonl") if q.type in ("visual_screenshot", "visual_chart")]
    assert len(qs) == 45
    leaks = []
    for q in qs:
        text = docs[q.evidence[0]["doc"]]
        ans = q.answer["groups"][0][0]
        if re.search(r"(?<![\w.-])" + re.escape(ans) + r"(?![\w-])", text, re.I):
            leaks.append(q.qid)
    assert leaks == []


def test_end_to_end_ingest_ask_save_load(synth, tmp_path):
    pytest.importorskip("pytesseract")
    from documind.embedding import HashEmbedder, StubClipEmbedder
    from documind.ingest.pipeline import ingest_path
    from documind.ingest.vision import TesseractVision
    from documind.pipeline import DocuMind

    ingest_path(synth / "corpus", tmp_path / "ix", "layout", "hash", None, "stub", None, TesseractVision(), log=lambda *_: None)
    dm = DocuMind.load(tmp_path / "ix", use_extractive=True)
    ans, res = dm.ask("What is the fix for ERR-4401?")
    assert res.hits and res.hits[0].chunk.modality == "text"
    far, _ = dm.ask("zxqv wumpus gleeb flarn")  # nothing in the corpus matches
    assert far.abstained and far.abstain_reason.startswith("gate")


# ------------------------------------------------------------------------- judge + structured vision
def test_structured_vision_rendering_keeps_label_next_to_value():
    from documind.evaluation.metrics import needs_satisfied
    from documind.ingest.vision import parse_vision_json

    raw = json.dumps({"caption": "bar chart", "elements": [{"label": "NA", "value": "18.7"}, {"label": "EMEA", "value": "16.4"}],
                      "checkboxes": [{"label": "Legal cleared", "checked": True}, {"label": "Budget reviewed", "checked": False}],
                      "marks": [{"kind": "stamp", "text": "APPROVED"}], "visible_text": ["Revenue by Region"]})
    v = parse_vision_json("Here you go: " + raw)
    assert "NA: 18.7" in v.ocr_text and "Legal cleared: checked" in v.ocr_text and "Budget reviewed: not checked" in v.ocr_text
    assert needs_satisfied(v.ocr_text, [["NA", "18.7"], ["EMEA", "16.4"]], strict=True)


def test_ollama_vision_records_latency_and_tokens(server, tmp_path):
    Image.new("RGB", (64, 64), "white").save(tmp_path / "i.png")
    v = OllamaVision(OllamaClient(server), "qwen3.5:4b", mode="structured").describe(str(tmp_path / "i.png"))
    assert v.latency_s > 0 and v.backend.endswith(":structured")
    assert "Return" in _Fake.seen[-1]["messages"][-1]["content"] or "elements" in _Fake.seen[-1]["messages"][-1]["content"]


def test_router_uses_cheap_backend_only_for_text_dense_images():
    from documind.ingest.vision import RoutedVision, VisionResult

    class Fast:
        name = "fast"
        def __init__(self, words): self.words = words
        def describe(self, p): return VisionResult(ocr_text=" ".join(["w"] * self.words), latency_s=0.1)

    class Slow:
        name = "slow"
        def describe(self, p): return VisionResult(caption="vlm", latency_s=5.0)

    dense = RoutedVision(Fast(100), Slow(), min_words=40).describe("x")
    sparse = RoutedVision(Fast(5), Slow(), min_words=40).describe("x")
    assert dense.backend == "fast" and dense.latency_s == 0.1
    assert sparse.backend == "slow" and abs(sparse.latency_s - 5.1) < 1e-9   # probe cost is charged


def test_judge_parses_json_retries_and_flags_unparseable(server):
    from documind.evaluation.judge import Judge

    class Flaky:
        def __init__(self, outs): self.outs = list(outs)
        def chat(self, *a, **k): return self.outs.pop(0)

    ok = '{"answer": "partial", "citations": "supported", "reason": "missing one fact"}'
    assert Judge(Flaky(["garbage", ok]), "m").grade("q", {"kind": "groups", "groups": [["5"]]}, "a", {})["answer"] == "partial"
    bad = Judge(Flaky(["x", "y"]), "m").grade("q", None, "a", {})
    assert bad["error"] and bad["answer"] == "wrong"


def test_human_sheet_is_blind_and_calibration_pipeline_runs(tmp_path):
    from documind.evaluation.benchmark import Query
    from documind.evaluation.judge import calibrate, calibration_markdown, rule_labels, sample_for_human, write_sheet, read_sheet

    qs = [Query(f"q{i}", "factoid_text" if i % 2 else "table_lookup", "Q?", True, [], {"kind": "groups", "groups": [[str(i)]]}) for i in range(40)]
    recs = [{"qid": q.qid, "type": q.type, "question": "Q?", "answer": f"it is {i if i % 3 else 99}", "abstained": False, "stage": "full",
             "citations": [], "cited_texts": {}} for i, q in enumerate(qs)]
    blind, key = sample_for_human(recs, qs, n=30, seed=1)
    assert len(blind) == 30 and set(blind[0]) == {"row_id", "question", "reference", "answer", "cited_passages", "human_answer", "human_citations"}
    assert not any(k in blind[0] for k in ("judge", "rule", "label"))
    write_sheet(blind, tmp_path / "s.csv")
    sheet = read_sheet(tmp_path / "s.csv")
    qmap = {q.qid: q for q in qs}
    rid2qid = {k["row_id"]: k["qid"] for k in key}
    truth = {}
    for row in sheet:                                   # a "perfect human" who agrees with the rule grader
        row["qid"] = rid2qid[row["row_id"]]             # judge-kappa re-attaches the qid from the key
        r = next(x for x in recs if x["qid"] == row["qid"])
        truth[row["qid"]] = rule_labels(r, qmap[row["qid"]])
        row["human_answer"], row["human_citations"] = truth[row["qid"]]["answer"], truth[row["qid"]]["citations"]
    C = calibrate(sheet, {i: dict(v) for i, v in truth.items()}, {i: dict(v) for i, v in truth.items()})
    assert C["judge_answer_kappa"]["kappa"] == 1.0
    assert "Decision rule" in calibration_markdown(C, "m")
