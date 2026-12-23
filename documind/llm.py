"""Thin Ollama HTTP client (no LangChain needed) plus a no-LLM extractive baseline."""
from __future__ import annotations

import os
import re

import httpx

from documind import determinism

_THINK = re.compile(r"<think>.*?</think>", re.S)


class OllamaError(RuntimeError):
    pass


class OllamaClient:
    def __init__(self, host: str = "http://localhost:11434", timeout: float = 600.0):
        self.host = host.rstrip("/")
        self.timeout = timeout

    # -- chat ---------------------------------------------------------------
    def chat(self, *a, **kw) -> str:
        return self.chat_full(*a, **kw)[0]

    def chat_full(
        self,
        model: str,
        messages: list[dict],
        images: list[str] | None = None,
        temperature: float | None = None,
        seed: int | None = None,
        think: bool | None = None,
        json_mode: bool = False,
        num_ctx: int | None = 8192,
    ) -> tuple[str, dict]:
        """Single non-streaming chat call; returns (text, stats). stats has prompt/output token counts
        and wall time as reported by Ollama (used for the vision cost/latency ablation). ``images`` are base64 PNG/JPEG strings attached to
        the last user message. temperature=0 + a fixed seed (documind.determinism) keeps evaluation runs low-variance (not bit-identical).
        A non-zero temperature is refused: it would make a reported number unrepeatable."""
        temperature = determinism.TEMPERATURE if temperature is None else temperature
        seed = determinism.seed() if seed is None else seed
        if temperature != 0.0:
            raise ValueError(f"temperature={temperature}: evaluation calls must be pinned to temperature 0 (documind.determinism)")
        determinism.record(model, temperature, seed)
        msgs = [dict(m) for m in messages]
        if images:
            msgs[-1]["images"] = images
        options: dict = {"temperature": temperature, "seed": seed}
        if num_ctx:
            options["num_ctx"] = num_ctx
        # Keep the model loaded between questions: reloading a 3-7B model from disk is a large share of the wait on a laptop.
        payload: dict = {"model": model, "messages": msgs, "stream": False, "options": options, "keep_alive": os.environ.get("OLLAMA_KEEP_ALIVE", "30m")}
        if json_mode:
            payload["format"] = "json"
        if think is not None:
            payload["think"] = think
        try:
            r = httpx.post(f"{self.host}/api/chat", json=payload, timeout=self.timeout)
            if r.status_code == 400 and "think" in payload:
                # older Ollama / non-thinking model: retry without the flag
                payload.pop("think")
                r = httpx.post(f"{self.host}/api/chat", json=payload, timeout=self.timeout)
            r.raise_for_status()
        except httpx.HTTPError as exc:
            raise OllamaError(f"Ollama request failed ({self.host}): {exc}") from exc
        body = r.json()
        content = body.get("message", {}).get("content", "")
        stats = {"prompt_tokens": body.get("prompt_eval_count", 0), "output_tokens": body.get("eval_count", 0),
                 "total_s": body.get("total_duration", 0) / 1e9}
        return _THINK.sub("", content).strip(), stats

    def preload(self, model: str, keep_alive: str | None = None) -> None:
        """Load a model into memory now (empty prompt) so the first real question doesn't pay for it. Best effort."""
        try:
            httpx.post(f"{self.host}/api/generate", json={"model": model, "keep_alive": keep_alive or os.environ.get("OLLAMA_KEEP_ALIVE", "30m")}, timeout=self.timeout)
        except httpx.HTTPError:
            pass

    # -- introspection (used by `documind doctor`) ----------------------------
    def list_models(self) -> list[str]:
        try:
            r = httpx.get(f"{self.host}/api/tags", timeout=10)
            r.raise_for_status()
        except httpx.HTTPError as exc:
            raise OllamaError(f"Cannot reach Ollama at {self.host}: {exc}") from exc
        return [m["name"] for m in r.json().get("models", [])]

    def capabilities(self, model: str) -> list[str]:
        try:
            r = httpx.post(f"{self.host}/api/show", json={"model": model}, timeout=10)
            r.raise_for_status()
        except httpx.HTTPError as exc:
            raise OllamaError(f"Cannot inspect {model}: {exc}") from exc
        return r.json().get("capabilities", [])


class ExtractiveBaseline:
    """No-LLM baseline: return the context sentence that best overlaps the question,
    cited to its chunk. Useful as a floor in evaluation and for offline smoke tests."""

    name = "extractive-baseline"

    def answer(self, question: str, context_blocks: list[tuple[int, str]]) -> str:
        from documind.text import sentence_spans, tokenize

        q = set(tokenize(question))
        best, best_score = None, 0.0
        for n, text in context_blocks:
            for s, e in sentence_spans(text):
                sent = text[s:e].strip()
                toks = set(tokenize(sent))
                score = len(q & toks) / (len(q) or 1)
                if score > best_score:
                    best, best_score = (n, sent), score
        if not best:
            return "INSUFFICIENT_EVIDENCE"
        return f"{best[1]} [{best[0]}]"
