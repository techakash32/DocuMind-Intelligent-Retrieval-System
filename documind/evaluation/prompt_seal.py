"""Hashes of every prompt and decoding option that can change a reported number.

`bench seal` records them; `report build`, `gate-check`, `eval run --split test` and `eval judge-run` refuse on a mismatch. Before this, the seal covered the split,
the benchmark and the permitted sentences, so a judge rubric edited after grading (invalidating kappa) or a VLM prompt changed mid-run was not caught.

Prompts that are Python strings are hashed verbatim. Code that BUILDS or PARSES a prompt/response (context formatting, VLM-JSON rendering, the judge's
input and parser) is hashed by source text: an edit there changes the measurement as surely as a prompt edit does.
"""
from __future__ import annotations

import hashlib
import inspect
import json
from pathlib import Path


def _h(x: str) -> str:
    return hashlib.sha256(x.encode("utf-8")).hexdigest()


def _src(*objs) -> str:
    return "\n".join(inspect.getsource(o) for o in objs)


def current_prompt_hashes() -> dict[str, str]:
    from documind import determinism
    from documind.evaluation import judge
    from documind.evaluation.prereg import VISUAL_LEXICON
    from documind import generation
    from documind.ingest import vision

    return {
        "answerer_system_prompt": _h(generation.SYSTEM_PROMPT + "\n" + generation.ABSTAIN_TOKEN),
        "answerer_context_format": _h(_src(generation.format_context, generation.build_messages)),
        "vlm_caption_prompt": _h(vision.VISION_PROMPT),
        "vlm_structured_prompt": _h(vision.STRUCTURED_PROMPT),
        "vlm_output_rendering": _h(_src(vision.render_structured, vision.parse_vision_json)),
        "judge_rubric": _h(judge.RUBRIC),
        "judge_io": _h(_src(judge.render_reference, judge._parse, judge.Judge.grade)),
        "router_lexicon": _h(json.dumps(VISUAL_LEXICON)),
        "decoding": _h(json.dumps(determinism.decoding(), sort_keys=True)),
    }


# the subset that the judge's calibration depends on (checked against kappa.json)
JUDGE_KEYS = ("judge_rubric", "judge_io", "decoding")


def mismatches(sealed: dict[str, str] | None, current: dict[str, str] | None = None, keys=None) -> list[str]:
    """Human-readable differences between the sealed hashes and the current (or a run's recorded) hashes."""
    if not sealed:
        return ["the seal has no prompt hashes (it predates prompt sealing): re-run `bench seal` while the test ledger is empty"]
    cur = current if current is not None else current_prompt_hashes()
    out = []
    for k in (keys or sorted(sealed)):
        if k not in sealed:
            continue
        if cur.get(k) != sealed[k]:
            out.append(f"{k} differs from the sealed value (sealed {sealed[k][:8]}, now {(cur.get(k) or 'missing')[:8]})")
    return out


def sealed_hashes(seal_path: Path = Path("bench/prereg.lock.json")) -> dict | None:
    p = Path(seal_path)
    return json.loads(p.read_text(encoding="utf-8")).get("prompt_hashes") if p.exists() else None
