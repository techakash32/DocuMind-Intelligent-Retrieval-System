"""Pinned decoding for every model call that can influence a reported number (answerer, VLM, judge).

temperature is fixed at 0 and the seed is fixed (override with DOCUMIND_SEED *before* sealing: the decoding options are part of the sealed prompt hashes).
Ollama on a GPU is NOT bit-exact even at temperature 0 (kernel scheduling and batch effects), so the honest claim is
"low variance, not bit-identical": the canary measures it (`determinism_repeat`) and every run records the options that were actually sent.
"""
from __future__ import annotations

import os

TEMPERATURE = 0.0
NOTE = "temperature 0 and a fixed seed on the answerer, the VLM and the judge: low variance, not bit-identical (Ollama on a GPU is not bit-exact)"


def seed() -> int:
    return int(os.getenv("DOCUMIND_SEED", "0"))


def decoding() -> dict:
    return {"temperature": TEMPERATURE, "seed": seed()}


# every (model, temperature, seed) actually sent to Ollama in this process; written into run_meta so "I pinned it" is a record, not a claim
SEEN: set[tuple[str, float, int]] = set()


def record(model: str, temperature: float, seed_: int) -> None:
    SEEN.add((model, float(temperature), int(seed_)))


def run_record() -> dict:
    return {**decoding(), "note": NOTE, "sent": sorted([{"model": m, "temperature": t, "seed": s} for m, t, s in SEEN], key=lambda d: d["model"])}
