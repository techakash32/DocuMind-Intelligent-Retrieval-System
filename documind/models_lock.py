"""Pin model revisions. Hashes are resolved from YOUR local Hugging Face cache after a first real run
(`python -m documind lock-models`), never typed by hand, then honoured on every later load."""
from __future__ import annotations

import json
from pathlib import Path

LOCK_PATH = Path("models.lock.json")


def hf_repo(name: str) -> str:
    return name if "/" in name else f"sentence-transformers/{name}"


def load_lock(path: Path = LOCK_PATH) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def revision_for(name: str, path: Path = LOCK_PATH) -> str | None:
    return load_lock(path).get(hf_repo(name))


def _local_snapshot_hash(repo_id: str) -> str:
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo_id, local_files_only=True)).name  # .../snapshots/<commit-hash>


def lock_models(names: list[str], path: Path = LOCK_PATH, resolver=_local_snapshot_hash) -> dict:
    lock = load_lock(path)
    for n in names:
        lock[hf_repo(n)] = resolver(hf_repo(n))
    path.write_text(json.dumps(lock, indent=2, sort_keys=True), encoding="utf-8")
    return lock
