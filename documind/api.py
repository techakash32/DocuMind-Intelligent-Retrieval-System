"""FastAPI service. Auth is enforced when API_KEY is set (constant-time compare)."""
from __future__ import annotations

import os
import secrets
from functools import lru_cache

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from documind.config import get_settings

app = FastAPI(title="DocuMind", version="0.2.0")

# Opt-in CORS for a separately hosted frontend, e.g. DOCUMIND_CORS_ORIGINS="https://app.example.com".
# Unset (the default) adds nothing; the Vite dev server uses a proxy and does not need it.
_origins = [o.strip() for o in os.environ.get("DOCUMIND_CORS_ORIGINS", "").split(",") if o.strip()]
if _origins:
    app.add_middleware(CORSMiddleware, allow_origins=_origins, allow_methods=["GET", "POST"], allow_headers=["Content-Type", "X-API-Key"])


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    k: int = Field(5, ge=1, le=20)
    trace: bool = False


@lru_cache(maxsize=1)
def _dm():
    from documind.pipeline import DocuMind

    return DocuMind.load()


def _auth(x_api_key: str | None = Header(default=None)):
    key = get_settings().api_key
    if key and not (x_api_key and secrets.compare_digest(x_api_key, key)):
        raise HTTPException(status_code=401, detail="invalid API key")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat", dependencies=[Depends(_auth)])
def chat(req: ChatRequest):
    try:
        dm = _dm()
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    ans, res = dm.ask(req.question, k=req.k)
    body = ans.to_dict()
    if req.trace:
        body["trace"] = {"features": res.features, "hits": [{"chunk": h.chunk.chunk_id, "score": h.score, "channel_ranks": h.channel_ranks} for h in res.hits[: req.k]]}
    return body
