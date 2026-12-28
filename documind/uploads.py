"""Document library behind the web UI.

Files uploaded through the API live in one folder (DOCUMIND_UPLOAD_DIR, default data/uploads). After every
change the whole folder is re-indexed in a background thread into the normal index directory, and the API
drops its cached pipeline so the next /chat call answers from the new index.

Note: this folder is the *managed library*. Re-indexing replaces whatever index was there before, including
one built from another folder with `documind ingest`; `status()["managed"]` tells the UI when that is the case.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import threading
import time
from pathlib import Path
from typing import Callable

from documind.config import get_settings
from documind.ingest.parsers import SUPPORTED_EXTS

MAX_BYTES = int(os.environ.get("DOCUMIND_MAX_UPLOAD_MB", "25")) * 1024 * 1024
_INDEX_FILES = ("chunks.jsonl", "docs.json", "text_vecs.npy", "clip_vecs.npy", "meta.json")

_lock = threading.Lock()
_job: dict = {"state": "idle", "message": "", "started": None, "finished": None, "vision": None, "vision_note": "", "vision_error": ""}


def upload_dir() -> Path:
    d = Path(os.environ.get("DOCUMIND_UPLOAD_DIR", "data/uploads"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def safe_name(name: str) -> str:
    """Strip any path, replace odd characters, and allow only formats the parsers understand."""
    base = Path((name or "").replace("\\", "/")).name
    base = re.sub(r"[^\w.\- ]", "_", base).strip(" .")
    if not base or Path(base).suffix.lower() not in SUPPORTED_EXTS:
        raise ValueError(f"unsupported file type: {name!r}. Allowed: {', '.join(sorted(SUPPORTED_EXTS))}")
    return base


def _meta() -> dict | None:
    p = Path(get_settings().index_dir) / "meta.json"
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _chunk_counts() -> dict[str, tuple[int, bool]]:
    """doc_id -> (chunk count, has readable text). An image chunk with no caption and no OCR carries only its filename."""
    p = Path(get_settings().index_dir) / "chunks.jsonl"
    counts: dict[str, tuple[int, bool]] = {}
    try:
        with p.open(encoding="utf-8") as f:
            for line in f:
                c = json.loads(line)
                n, ok = counts.get(c.get("doc_id"), (0, False))
                m = c.get("meta") or {}
                readable = c.get("modality") != "image" or bool(m.get("caption") or m.get("ocr"))
                counts[c.get("doc_id")] = (n + 1, ok or readable)
    except (OSError, ValueError):
        pass
    return counts


def _find_tesseract() -> bool:
    """True when the Tesseract program is usable. Looks beyond PATH (TESSERACT_CMD, the default Windows install folders),
    because the Windows installer does not add itself to PATH."""
    try:
        import pytesseract
    except ImportError:
        return False
    cands = [
        os.environ.get("TESSERACT_CMD"),
        pytesseract.pytesseract.tesseract_cmd,
        shutil.which("tesseract"),
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    ]
    for c in dict.fromkeys(filter(None, cands)):
        pytesseract.pytesseract.tesseract_cmd = c
        try:
            pytesseract.get_tesseract_version()
            return True
        except Exception:  # noqa: BLE001
            continue
    return False


def _vision_kind(s) -> tuple[str, str]:
    """DOCUMIND_UPLOAD_VISION = auto (default) | ollama | tesseract | none. Returns (kind, why-nothing-is-available).
    auto: an installed Ollama vision model first, then Tesseract OCR, else none. An explicit 'tesseract' whose program
    is missing falls back to auto instead of silently reading nothing."""
    kind = os.environ.get("DOCUMIND_UPLOAD_VISION", "auto").lower()
    why = []
    if kind == "both":  # highest accuracy: vision model + OCR together; degrade to whichever one is available
        have_vlm = False
        try:
            from documind.llm import OllamaClient

            have_vlm = s.vision_model in OllamaClient(s.ollama_host).list_models()
            if not have_vlm:
                why.append(f"the vision model {s.vision_model} is not installed (run: ollama pull {s.vision_model})")
        except Exception:  # noqa: BLE001
            why.append("Ollama is not reachable (start the Ollama app)")
        have_ocr = _find_tesseract()
        if not have_ocr:
            why.append("Tesseract is not installed")
        if have_vlm and have_ocr:
            return "both", ""
        if have_vlm:
            return "ollama", "; ".join(why)
        if have_ocr:
            return "tesseract", "; ".join(why)
        return "none", "; ".join(why)
    if kind == "tesseract":
        if _find_tesseract():
            return "tesseract", ""
        why.append("DOCUMIND_UPLOAD_VISION=tesseract but the Tesseract program is not installed (install it from github.com/UB-Mannheim/tesseract/wiki)")
    elif kind != "auto":
        return kind, ""
    try:
        from documind.llm import OllamaClient

        if s.vision_model in OllamaClient(s.ollama_host).list_models():
            return "ollama", ""
        why.append(f"Ollama is running but the vision model {s.vision_model} is not installed (run: ollama pull {s.vision_model})")
    except Exception:  # noqa: BLE001
        why.append("Ollama is not reachable (start the Ollama app)")
    if kind != "tesseract":
        if _find_tesseract():
            return "tesseract", ""
        why.append("Tesseract OCR is not installed")
    return "none", "; ".join(why)


class _Recording:
    """Remembers the first image-reading failure so the UI can show the real cause."""

    def __init__(self, inner):
        self.inner, self.name = inner, inner.name

    def describe(self, path):
        try:
            r = self.inner.describe(path)
        except Exception as e:  # noqa: BLE001
            _job["vision_error"] = _job["vision_error"] or f"{type(e).__name__}: {str(e)[:240]}"
            raise
        if r.error:
            _job["vision_error"] = _job["vision_error"] or r.error
        return r


def list_documents() -> list[dict]:
    counts = _chunk_counts()
    out = []
    for p in sorted(upload_dir().iterdir()):
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS:
            st = p.stat()
            n, readable = counts.get(p.name, (None, True))
            out.append({"name": p.name, "kind": p.suffix.lstrip(".").upper(), "size": st.st_size, "modified": int(st.st_mtime), "chunks": n, "readable": readable})
    return out


def status() -> dict:
    meta = _meta()
    managed = bool(meta) and Path(meta.get("source", "")).resolve() == upload_dir().resolve()
    return {
        "job": dict(_job),
        "index": None if not meta else {"chunks": meta.get("n_chunks"), "images": meta.get("n_images"), "source": meta.get("source"), "managed": managed},
        "max_upload_mb": MAX_BYTES // (1024 * 1024),
        "allowed": sorted(SUPPORTED_EXTS),
    }


def busy() -> bool:
    return _job["state"] == "running"


def start_reindex(on_done: Callable[[], None]) -> bool:
    """Start a background rebuild. Returns False if one is already running."""
    if not _lock.acquire(blocking=False):
        return False
    _job.update(state="running", message="Reading documents…", started=time.time(), finished=None)
    threading.Thread(target=_run, args=(on_done,), daemon=True).start()
    return True


def _clear_index(idx: Path) -> None:
    for f in _INDEX_FILES:
        (idx / f).unlink(missing_ok=True)
    shutil.rmtree(idx / "images", ignore_errors=True)


def _run(on_done: Callable[[], None]) -> None:
    try:
        s = get_settings()
        idx = Path(s.index_dir)
        src = upload_dir()
        if not any(p.is_file() and p.suffix.lower() in SUPPORTED_EXTS for p in src.iterdir()):
            _clear_index(idx)
            _job.update(state="done", message="Library is empty.")
            return

        from documind.cli import _vision_backend
        from documind.ingest.pipeline import ingest_path
        from documind.ingest.vision import CachedVision

        old = _meta() or {}
        text_kind = old.get("text_kind", os.environ.get("DOCUMIND_UPLOAD_TEXT", "st"))  # st | hash (hash needs no model download)
        clip_kind = old.get("clip_kind", os.environ.get("DOCUMIND_UPLOAD_CLIP", "clip"))
        vision_kind, note = _vision_kind(s)
        _job.update(vision=vision_kind, vision_note=note, vision_error="")
        idx.mkdir(parents=True, exist_ok=True)
        if vision_kind == "both":
            from documind.ingest.vision import CombinedVision, OllamaVision, TesseractVision
            from documind.llm import OllamaClient

            vb = CombinedVision(TesseractVision(), OllamaVision(OllamaClient(s.ollama_host), s.vision_model))
        else:
            vb = _vision_backend(vision_kind, s)
        if vision_kind != "none":
            vb = CachedVision(_Recording(vb), idx / "vision_cache.json")
        shutil.rmtree(idx / "images", ignore_errors=True)

        def log(msg: str) -> None:
            _job["message"] = str(msg)

        t0 = time.time()
        ingest_path(src, idx, "layout", text_kind, s.embedding_model, clip_kind, s.clip_model, vb, log=log, embed_cache=idx / "embed_cache.npz")
        _job.update(state="done", message=f"Index updated in {time.time() - t0:.0f}s.")
    except (Exception, SystemExit) as e:  # noqa: BLE001  (ingest_path signals "nothing to index" with SystemExit)
        _job.update(state="error", message=str(e) or e.__class__.__name__)
    finally:
        _job["finished"] = time.time()
        try:
            on_done()
        finally:
            _lock.release()
