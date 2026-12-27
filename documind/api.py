"""FastAPI service. Auth is enforced when API_KEY is set (constant-time compare)."""
from __future__ import annotations

import os
import secrets
from pathlib import Path
from functools import lru_cache

from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from documind import smalltalk, uploads
from documind.config import get_settings

app = FastAPI(title="DocuMind", version="0.2.0")

# Opt-in CORS for a separately hosted frontend, e.g. DOCUMIND_CORS_ORIGINS="https://app.example.com".
# Unset (the default) adds nothing; the Vite dev server uses a proxy and does not need it.
_origins = [o.strip() for o in os.environ.get("DOCUMIND_CORS_ORIGINS", "").split(",") if o.strip()]
if _origins:
    app.add_middleware(CORSMiddleware, allow_origins=_origins, allow_methods=["GET", "POST", "DELETE"], allow_headers=["Content-Type", "X-API-Key"])


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    k: int = Field(5, ge=1, le=20)
    trace: bool = False


@lru_cache(maxsize=1)
def _dm():
    from documind.pipeline import DocuMind

    return DocuMind.load()


def _warm() -> None:
    """After the index changes, reload the pipeline and the answer model in the background so the next question is fast."""
    _dm.cache_clear()

    def work():
        try:
            dm = _dm()
            dm.llm.preload(dm.llm_model)
        except Exception:  # noqa: BLE001  (no index yet, or Ollama not running: the first /chat reports it)
            pass

    import threading

    threading.Thread(target=work, daemon=True).start()


def _auth(x_api_key: str | None = Header(default=None)):
    key = get_settings().api_key
    if key and not (x_api_key and secrets.compare_digest(x_api_key, key)):
        raise HTTPException(status_code=401, detail="invalid API key")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat", dependencies=[Depends(_auth)])
def chat(req: ChatRequest):
    has_docs = (Path(get_settings().index_dir) / "meta.json").exists()
    talk = smalltalk.reply(req.question, has_docs)
    if talk is not None:
        return {"question": req.question, "answer": talk, "abstained": False, "abstain_reason": "", "citations": [], "context_ids": [],
                "warnings": [], "gate_score": None, "timings": {}, "smalltalk": True}
    if uploads.busy() and not _dm.cache_info().currsize:
        raise HTTPException(status_code=503, detail="The index is being rebuilt. Try again in a moment.")
    try:
        dm = _dm()
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    ans, res = dm.ask(req.question, k=req.k)
    body = ans.to_dict()
    if req.trace:
        body["trace"] = {"features": res.features, "hits": [{"chunk": h.chunk.chunk_id, "score": h.score, "channel_ranks": h.channel_ranks} for h in res.hits[: req.k]]}
    return body


# ------------------------------------------------------------------ document library (web UI)
@app.get("/documents", dependencies=[Depends(_auth)])
def documents():
    """Uploaded files, plus the index status and the state of the background re-index job."""
    return {"documents": uploads.list_documents(), **uploads.status()}


@app.post("/upload", dependencies=[Depends(_auth)], status_code=202)
async def upload(files: list[UploadFile] = File(...)):
    """Save one or more files into the library and re-index in the background (poll GET /documents)."""
    if uploads.busy():
        raise HTTPException(status_code=409, detail="An index update is already running. Wait for it to finish.")
    saved, rejected = [], []
    dest = uploads.upload_dir()
    for f in files:
        try:
            name = uploads.safe_name(f.filename or "")
        except ValueError as e:
            rejected.append({"file": f.filename, "reason": str(e)})
            continue
        tmp = dest / (name + ".part")
        size = 0
        try:
            with tmp.open("wb") as out:
                while chunk := await f.read(1024 * 1024):
                    size += len(chunk)
                    if size > uploads.MAX_BYTES:
                        raise ValueError(f"larger than {uploads.MAX_BYTES // (1024 * 1024)} MB")
                    out.write(chunk)
            if size == 0:
                raise ValueError("file is empty")
            tmp.replace(dest / name)
            saved.append(name)
        except ValueError as e:
            tmp.unlink(missing_ok=True)
            rejected.append({"file": f.filename, "reason": str(e)})
    if saved and not uploads.start_reindex(_warm):
        raise HTTPException(status_code=409, detail="An index update is already running. Wait for it to finish.")
    if not saved:
        raise HTTPException(status_code=400, detail={"message": "no files accepted", "rejected": rejected})
    return {"saved": saved, "rejected": rejected}


@app.delete("/documents/{name}", dependencies=[Depends(_auth)])
def delete_document(name: str):
    if uploads.busy():
        raise HTTPException(status_code=409, detail="An index update is already running. Wait for it to finish.")
    try:
        path = uploads.upload_dir() / uploads.safe_name(name)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    if not path.is_file():
        raise HTTPException(status_code=404, detail="no such document")
    path.unlink()
    uploads.start_reindex(_warm)
    return {"deleted": path.name}


@app.post("/reindex", dependencies=[Depends(_auth)], status_code=202)
def reindex():
    """Rebuild the index from the uploaded files (e.g. after fixing Ollama/Tesseract) without uploading again."""
    if uploads.busy() or not uploads.start_reindex(_warm):
        raise HTTPException(status_code=409, detail="An index update is already running. Wait for it to finish.")
    return {"started": True}
