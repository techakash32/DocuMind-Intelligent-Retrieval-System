"""Runtime settings, read from environment variables (and an optional .env file)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field

try:  # optional dependency
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass


def _env(name: str, default: str) -> str:
    return os.getenv(name, default)


@dataclass
class Settings:
    ollama_host: str = field(default_factory=lambda: _env("OLLAMA_HOST", "http://localhost:11434"))
    llm_model: str = field(default_factory=lambda: _env("OLLAMA_LLM_MODEL", "qwen2.5:7b"))
    vision_model: str = field(default_factory=lambda: _env("OLLAMA_VISION_MODEL", "qwen3.5:4b"))
    embedding_model: str = field(default_factory=lambda: _env("EMBEDDING_MODEL", "all-MiniLM-L6-v2"))
    clip_model: str = field(default_factory=lambda: _env("CLIP_MODEL", "clip-ViT-B-32"))
    index_dir: str = field(default_factory=lambda: _env("INDEX_DIR", "data/index"))
    # Ollama's default context window is small and *silently truncates* prompts.
    num_ctx: int = field(default_factory=lambda: int(_env("OLLAMA_NUM_CTX", "8192")))
    api_key: str | None = field(default_factory=lambda: os.getenv("API_KEY"))


def get_settings() -> Settings:
    return Settings()
