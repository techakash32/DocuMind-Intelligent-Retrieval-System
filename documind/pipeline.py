"""End-to-end question answering: retrieve -> gate -> generate -> cite -> verify."""
from __future__ import annotations

import re

import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from documind import facts
from documind.config import Settings, get_settings
from documind.generation import ABSTAIN_TOKEN, build_messages, resolve_citations
from documind.guardrail import EvidenceGate, post_check
from documind.index import HybridIndex
from documind.ingest.pipeline import embedders_from_meta
from documind.ingest.vision import image_to_b64
from documind.llm import ExtractiveBaseline, OllamaClient
from documind.retrieval.retriever import Retriever, RetrieverConfig, RetrievalResult


@dataclass
class Answer:
    question: str
    answer: str
    abstained: bool
    abstain_reason: str = ""
    citations: list[dict] = field(default_factory=list)
    context_ids: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    gate_score: float = 0.0
    timings: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


class DocuMind:
    def __init__(
        self,
        index: HybridIndex,
        retriever: Retriever,
        llm: OllamaClient | None = None,
        llm_model: str = "qwen2.5:7b",
        gate: EvidenceGate | None = None,
        strict_postcheck: bool = False,
        attach_images: bool = False,
        vision_model: str | None = None,
        use_extractive: bool = False,
        num_ctx: int = 8192,
    ):
        self.index, self.retriever = index, retriever
        self.llm, self.llm_model = llm, llm_model
        self.gate = gate or EvidenceGate()
        self.strict_postcheck = strict_postcheck
        self.attach_images, self.vision_model = attach_images, vision_model
        self.extractive = ExtractiveBaseline() if use_extractive else None
        self.num_ctx = num_ctx

    @classmethod
    def load(cls, index_dir: str | Path | None = None, settings: Settings | None = None, retriever_config: RetrieverConfig | None = None, **kw) -> "DocuMind":
        s = settings or get_settings()
        index_dir = Path(index_dir or s.index_dir)
        index = HybridIndex.load(index_dir)
        te, ce = embedders_from_meta(index.meta)
        retr = Retriever(index, te, ce, retriever_config)
        gate = EvidenceGate.load(index_dir / "gate.json")
        kw.setdefault("llm", OllamaClient(s.ollama_host))
        kw.setdefault("llm_model", s.llm_model)
        kw.setdefault("vision_model", s.vision_model)
        kw.setdefault("num_ctx", s.num_ctx)
        return cls(index, retr, gate=gate, **kw)

    # ---------------------------------------------------------------------- ask
    def chunk_text(self, chunk_id: str, limit: int = 700) -> str:
        if not hasattr(self, "_by_id"):
            self._by_id = {c.chunk_id: c for c in self.index.chunks}
        return self._by_id[chunk_id].text[:limit]

    def ask(self, question: str, k: int = 5, depth: int = 30) -> tuple[Answer, RetrievalResult]:
        t0 = time.perf_counter()
        res = self.retriever.retrieve(question, depth=max(depth, k))
        ctx = [h.chunk for h in res.hits[:k]]
        t1 = time.perf_counter()
        ans = Answer(question, "", False, context_ids=[c.chunk_id for c in ctx], timings={"retrieve_s": round(t1 - t0, 3)})

        gd = self.gate.decide(res.features)
        ans.gate_score = round(gd.score, 4)
        if not ctx or gd.abstain:
            ans.answer = "I couldn't find enough evidence in the indexed documents to answer that."
            ans.abstained, ans.abstain_reason = True, "gate:" + (gd.reason or "no results")
            return ans, res

        det = facts.answer(question, ctx) if self.extractive is None else None
        if det is not None:  # clean chart/table pairs: answer by code, no model call
            ans.answer, ans.citations = det[0], resolve_citations(det[0], ctx)
            ans.timings["generate_s"] = round(time.perf_counter() - t1, 3)
            ans.timings["deterministic"] = 1
            return ans, res

        if self.extractive is not None:
            raw = self.extractive.answer(question, [(i, c.body) for i, c in enumerate(ctx, 1)])
        else:
            images, model = None, self.llm_model
            if self.attach_images:
                imgs = [c.image_path for c in ctx if c.modality == "image"][:2]
                if imgs:
                    images, model = [image_to_b64(p) for p in imgs], self.vision_model or self.llm_model
            raw, st = self.llm.chat_full(model, build_messages(question, ctx), images=images, num_ctx=self.num_ctx)
            ans.timings["prompt_tokens"], ans.timings["output_tokens"] = st.get("prompt_tokens", 0), st.get("output_tokens", 0)
        ans.timings["generate_s"] = round(time.perf_counter() - t1, 3)

        if raw.strip().upper().startswith(ABSTAIN_TOKEN):
            ans.answer = "I couldn't find enough evidence in the indexed documents to answer that."
            ans.abstained, ans.abstain_reason = True, "model:insufficient_evidence"
            return ans, res

        if len(re.sub(r"\[\d+\]|[\s.,;:!?-]", "", raw)) < 3 and self.extractive is None:
            # the model returned only a citation: ask once more for a real sentence
            msgs = build_messages(question, ctx) + [
                {"role": "assistant", "content": raw},
                {"role": "user", "content": "Answer the question in a full sentence using the numbers in the context, with a citation like [1]. If the context does not state it, reply INSUFFICIENT_EVIDENCE."},
            ]
            raw, _ = self.llm.chat_full(self.llm_model, msgs, num_ctx=self.num_ctx)
            ans.timings["generate_s"] = round(time.perf_counter() - t1, 3)
            if raw.strip().upper().startswith(ABSTAIN_TOKEN) or len(re.sub(r"\[\d+\]|[\s.,;:!?-]", "", raw)) < 3:
                ans.answer = "I couldn't find enough evidence in the indexed documents to answer that."
                ans.abstained, ans.abstain_reason = True, "model:empty_or_insufficient"
                return ans, res

        chk = post_check(raw, ctx)
        if chk["dangling_citations"]:
            ans.warnings.append(f"dangling citations: {chk['dangling_citations']}")
        if not chk["has_citation"]:
            ans.warnings.append("answer has no citations")
        if chk["unsupported"]:
            ans.warnings.append(f"unsupported values not found in context: {chk['unsupported']}")
            if self.strict_postcheck:
                ans.answer = "I couldn't verify that answer against the indexed documents."
                ans.abstained, ans.abstain_reason = True, "post_check:unsupported_values"
                ans.citations = []
                return ans, res
        ans.answer = raw
        ans.citations = resolve_citations(raw, ctx)
        return ans, res
