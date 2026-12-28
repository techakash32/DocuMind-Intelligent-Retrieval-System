import time

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("multipart")
from fastapi.testclient import TestClient  # noqa: E402

from documind import uploads  # noqa: E402


def test_safe_name_strips_paths_and_rejects_types():
    assert uploads.safe_name("../../etc/Report v2.PDF") == "Report v2.PDF"
    assert uploads.safe_name("C:\\docs\\a.md") == "a.md"
    for bad in ("notes.txt", "", "..", "x.exe"):
        with pytest.raises(ValueError):
            uploads.safe_name(bad)


def test_upload_index_list_delete(tmp_path, monkeypatch):
    monkeypatch.setenv("INDEX_DIR", str(tmp_path / "index"))
    monkeypatch.setenv("DOCUMIND_UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setenv("DOCUMIND_UPLOAD_TEXT", "hash")  # no model download
    monkeypatch.setenv("DOCUMIND_UPLOAD_CLIP", "none")
    monkeypatch.delenv("API_KEY", raising=False)
    from documind.api import app

    c = TestClient(app)

    def wait():
        for _ in range(100):
            if c.get("/documents").json()["job"]["state"] != "running":
                return c.get("/documents").json()
            time.sleep(0.1)
        raise AssertionError("re-index did not finish")

    r = c.post("/upload", files=[("files", ("policy.md", b"# Refunds\n\nRefund within 30 days.\n")), ("files", ("bad.txt", b"x"))])
    assert r.status_code == 202 and r.json()["saved"] == ["policy.md"] and r.json()["rejected"][0]["file"] == "bad.txt"
    d = wait()
    assert d["job"]["state"] == "done" and d["documents"][0]["name"] == "policy.md" and d["documents"][0]["chunks"] >= 1
    assert d["index"]["managed"] is True

    assert c.post("/upload", files=[("files", ("x.txt", b"x"))]).status_code == 400
    assert c.delete("/documents/nope.md").status_code == 404
    assert c.delete("/documents/policy.md").status_code == 200
    d = wait()
    assert d["documents"] == [] and d["index"] is None


def test_smalltalk_only_matches_whole_messages():
    from documind import smalltalk

    for msg in ("hii", "Hello!", "heyyyy", "thanks", "what can you do", "Good morning"):
        assert smalltalk.reply(msg, True), msg
    assert "Upload a document" in smalltalk.reply("hello", False)
    for msg in ("hello, what are the growth engineer requirements", "what is growth engineer requirements", "summarise the policy"):
        assert smalltalk.reply(msg, True) is None, msg


def test_chat_small_talk_and_unreadable_image(tmp_path, monkeypatch):
    from PIL import Image

    monkeypatch.setenv("INDEX_DIR", str(tmp_path / "index"))
    monkeypatch.setenv("DOCUMIND_UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setenv("DOCUMIND_UPLOAD_TEXT", "hash")
    monkeypatch.setenv("DOCUMIND_UPLOAD_CLIP", "none")
    monkeypatch.setenv("DOCUMIND_UPLOAD_VISION", "none")
    monkeypatch.delenv("API_KEY", raising=False)
    from documind.api import app

    c = TestClient(app)
    r = c.post("/chat", json={"question": "hii"}).json()
    assert r["smalltalk"] is True and r["abstained"] is False and "Upload a document" in r["answer"]

    img = tmp_path / "photo.jpg"
    Image.new("RGB", (64, 64), "white").save(img)
    assert c.post("/upload", files=[("files", ("photo.jpg", img.read_bytes()))]).status_code == 202
    for _ in range(100):
        d = c.get("/documents").json()
        if d["job"]["state"] != "running":
            break
        time.sleep(0.1)
    assert d["documents"][0]["readable"] is False  # no OCR configured: only the filename was indexed
    assert "Ask me anything" in c.post("/chat", json={"question": "hello"}).json()["answer"]


def test_vision_cache_ignores_failed_or_empty_entries(tmp_path):
    from documind.ingest.vision import CachedVision, VisionResult

    img = tmp_path / "a.png"
    img.write_bytes(b"x")

    class Flaky:
        name = "flaky"
        calls = 0

        def describe(self, path):
            Flaky.calls += 1
            return VisionResult() if Flaky.calls == 1 else VisionResult(ocr_text="Growth Engineer requirements")

    cv = CachedVision(Flaky(), tmp_path / "cache.json")
    assert cv.describe(str(img)).ocr_text == ""  # first attempt came back empty ...
    assert cv.describe(str(img)).ocr_text == "Growth Engineer requirements"  # ... and was not remembered
    assert cv.describe(str(img)).ocr_text and Flaky.calls == 2  # the good result is cached


def test_combined_vision_keeps_union_and_flags_partial_results(tmp_path):
    from documind.ingest.vision import CombinedVision, VisionResult

    class Vlm:
        name = "vlm"

        def describe(self, path):
            return VisionResult(caption="A job post", ocr_text="AI Growth Engineer\nn8n, Make, Zapier")

    class Ocr:
        name = "ocr"

        def describe(self, path):
            return VisionResult(ocr_text="Al Growth Engineer\nSQL, REST APIs\nn8n  make  zapier")

    class Down:
        name = "down"

        def describe(self, path):
            raise RuntimeError("model unavailable")

    both = CombinedVision(Ocr(), Vlm()).describe("x.png")
    assert "n8n, Make, Zapier" in both.ocr_text and "SQL, REST APIs" in both.ocr_text and both.error == ""
    assert both.ocr_text.count("zapier") + both.ocr_text.count("Zapier") == 1  # duplicate line not repeated

    partial = CombinedVision(Ocr(), Down()).describe("x.png")
    assert "SQL, REST APIs" in partial.ocr_text and "only one reader worked" in partial.error  # not cached as final

    import pytest

    with pytest.raises(RuntimeError):
        CombinedVision(Down(), Down()).describe("x.png")


def test_smalltalk_compound_greeting():
    from documind import smalltalk
    for msg in ("hello how are you", "hi how r u", "hey, how are you?", "hello who are you"):
        assert smalltalk.reply(msg, True), msg
    assert smalltalk.reply("hello what are the growth engineer requirements", True) is None


def test_unfitted_gate_accepts_strong_dense_match_only():
    from documind.guardrail import EvidenceGate
    g = EvidenceGate()
    base = {"coverage_max3": 0.22, "coverage_top1": 0.2, "clip_top1": 0.0, "agree": 2.0}
    assert not g.decide({**base, "dense_top1": 0.55}).abstain      # paraphrase, relevant chunk
    assert g.decide({**base, "dense_top1": 0.15}).abstain          # unrelated
    assert not g.decide({**base, "coverage_max3": 0.5, "dense_top1": 0.1}).abstain


def test_cached_embedder_only_embeds_new_text(tmp_path):
    from documind.embedding import CachedEmbedder, HashEmbedder

    calls = []

    class Spy(HashEmbedder):
        def encode(self, texts, batch_size=64):
            calls.append(len(list(texts)))
            return super().encode(texts, batch_size)

    c = CachedEmbedder(Spy(), tmp_path / "c.npz")
    a = c.encode(["alpha", "beta"])
    c.save()
    c2 = CachedEmbedder(Spy(), tmp_path / "c.npz")
    b = c2.encode(["beta", "gamma", "alpha"])
    assert calls == [2, 1]
    assert (a[0] == b[2]).all() and b.shape[0] == 3


def test_citation_only_answer_is_retried_then_abstains(tmp_path):
    from documind.embedding import HashEmbedder
    from documind.guardrail import EvidenceGate
    from documind.index import HybridIndex  # noqa: F401
    from documind.ingest.pipeline import ingest_path
    from documind.pipeline import DocuMind
    from documind.retrieval.retriever import Retriever, RetrieverConfig

    src = tmp_path / "docs"
    src.mkdir()
    (src / "a.md").write_text("# Pricing\n\nThe Support plan costs 40 dollars per month.\n")
    import documind.ingest.pipeline as ip

    ix = ip.ingest_path(src, tmp_path / "ix", "layout", "hash", None, "none", None, None, log=lambda *_: None)

    class FakeLLM:
        def __init__(self, replies):
            self.replies, self.calls = list(replies), 0

        def chat_full(self, model, msgs, images=None, num_ctx=None):
            self.calls += 1
            return self.replies.pop(0), {}

    from documind.ingest.pipeline import embedders_from_meta

    te, ce = embedders_from_meta(ix.meta)
    retr = Retriever(ix, te, ce)
    llm = FakeLLM(["[1]", "The Support plan costs 40 dollars per month [1]."])
    a, _ = DocuMind(ix, retr, llm=llm, gate=EvidenceGate.permissive()).ask("What does the Support plan cost?")
    assert llm.calls == 2 and not a.abstained and "40" in a.answer
    llm2 = FakeLLM(["[1]", "[1]"])
    a2, _ = DocuMind(ix, retr, llm=llm2, gate=EvidenceGate.permissive()).ask("What does the Support plan cost?")
    assert a2.abstained and a2.abstain_reason == "model:empty_or_insufficient"
