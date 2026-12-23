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
