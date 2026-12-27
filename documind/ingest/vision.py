"""Turn images into indexable text: a caption and the text visible in the image.

Backends
--------
OllamaVision     a local vision-language model (default qwen3.5:4b) returns JSON
                 {caption, visible_text}
TesseractVision  classic OCR only (needs the tesseract binary + pytesseract)
NullVision       no extraction (pure-CLIP retrieval; also the "no OCR" ablation)

Results are cached by image-content hash + backend name, because re-captioning with
a 4B VLM on a laptop is by far the slowest step and ablations re-index repeatedly.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

VISION_PROMPT = (
    "You are the OCR and image-description component of a document search system. "
    "Respond with JSON only, using exactly these keys:\n"
    '{"caption": "<one or two sentences: what the image is (chart type, screenshot of what), '
    'and its title if it has one>", '
    '"visible_text": "<ALL text visible in the image, transcribed exactly, including every '
    'number and label, one item per line>"}\n'
    "Do not guess values that are not visible."
)


STRUCTURED_PROMPT = (
    "You are the extraction component of a document search system. Look at the image and respond with JSON only, "
    "using exactly these keys:\n"
    '{"caption": "<what the image is, with its title if any>", '
    '"elements": [{"label": "<label exactly as written>", "value": "<its value exactly as written>"}], '
    '"checkboxes": [{"label": "<text next to the box>", "checked": true}], '
    '"marks": [{"kind": "stamp|signature|handwriting", "text": "<text>"}], '
    '"visible_text": "<any other visible text>"}\n'
    "Rules: for a chart, put EACH bar as one element whose label is the category under/beside the bar and whose value is the number "
    "printed for that bar (never pair a number with a different bar). For forms and settings screens, one element per field. "
    "Set checked=true only if the box visibly contains a tick or cross. Do not guess values that are not visible; omit empty lists."
)


@dataclass
class VisionResult:
    caption: str = ""
    ocr_text: str = ""
    latency_s: float = 0.0
    tokens: int = 0
    backend: str = ""
    parsed: bool = True  # False when the model's reply was NOT valid JSON and the raw text was used as a caption (the canary flags this)
    error: str = ""  # non-empty when extraction RAISED (timeout, model down): the image has no text in the index; `eval run --split test` refuses to start on a degraded index


def render_structured(d: dict) -> VisionResult:
    """Flatten structured extraction into text lines that keep each label next to its value, so a
    text index (and the label-value proximity check) can use them."""
    lines = []
    for e in d.get("elements", []) or []:
        if isinstance(e, dict) and (e.get("label") or e.get("value")):
            lines.append(f"{e.get('label', '')}: {e.get('value', '')}".strip())
    for c in d.get("checkboxes", []) or []:
        if isinstance(c, dict):
            lines.append(f"{c.get('label', '')}: {'checked' if c.get('checked') else 'not checked'}")
    for m in d.get("marks", []) or []:
        if isinstance(m, dict):
            lines.append(f"{m.get('kind', 'mark')}: {m.get('text', '')}")
    vt = d.get("visible_text", "")
    if isinstance(vt, list):
        vt = "\n".join(str(x) for x in vt)
    if vt:
        lines.append(str(vt))
    return VisionResult(caption=str(d.get("caption", "")).strip(), ocr_text="\n".join(lines).strip())


def _load_resized(path: str, max_side: int = 1280):
    from PIL import Image

    img = Image.open(path)
    img = img.convert("RGB")
    if max(img.size) > max_side:
        img.thumbnail((max_side, max_side))
    return img


def image_to_b64(path: str, max_side: int = 1280) -> str:
    buf = io.BytesIO()
    _load_resized(path, max_side).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def parse_vision_json(raw: str) -> VisionResult:
    """Tolerant parser: models sometimes wrap JSON in prose or code fences."""
    raw = raw.strip()
    m = re.search(r"\{.*\}", raw, re.S)
    if m:
        try:
            d = json.loads(m.group(0))
            if any(k in d for k in ("elements", "checkboxes", "marks")):
                return render_structured(d)
            vt = d.get("visible_text", d.get("ocr_text", ""))
            if isinstance(vt, list):
                vt = "\n".join(str(x) for x in vt)
            return VisionResult(str(d.get("caption", "")).strip(), str(vt).strip())
        except json.JSONDecodeError:
            pass
    return VisionResult(caption=raw[:500], parsed=False)


class NullVision:
    name = "none"

    def describe(self, path: str) -> VisionResult:
        return VisionResult()


class TesseractVision:
    """Classic OCR with *row reconstruction*: words are regrouped into lines by bounding-box
    height so a label and the value beside it stay together ("Region  us-east-1"). Plain
    ``image_to_string`` emits them as unrelated lines. It still cannot associate a chart
    bar's value with the label under it, and it struggles with boxed UI values; those gaps
    are what the VLM backend is meant to close, and what the benchmark measures."""

    name = "tesseract"

    def describe(self, path: str) -> VisionResult:
        import time

        import pytesseract
        from statistics import median

        t0 = time.perf_counter()
        img = _load_resized(path, 2000)
        import os

        # TESSERACT_LANG e.g. "eng" (default) or "eng+hin" for mixed English/Hindi text; needs those language packs installed.
        d = pytesseract.image_to_data(img, lang=os.environ.get("TESSERACT_LANG", "eng"), config="--psm 12", output_type=pytesseract.Output.DICT)
        words = [
            (d["top"][i] + d["height"][i] / 2, d["left"][i], d["height"][i], t.strip())
            for i, t in enumerate(d["text"])
            if t.strip() and float(d["conf"][i]) >= 20
        ]
        if not words:
            return VisionResult(latency_s=time.perf_counter() - t0, backend=self.name)
        mh = median(w[2] for w in words)
        words.sort()
        rows, cur = [], [words[0]]
        for w in words[1:]:
            if abs(w[0] - median(x[0] for x in cur)) <= 0.6 * mh:
                cur.append(w)
            else:
                rows.append(cur)
                cur = [w]
        rows.append(cur)
        lines = [" ".join(x[3] for x in sorted(r, key=lambda x: x[1])) for r in rows]
        return VisionResult(ocr_text="\n".join(lines), latency_s=time.perf_counter() - t0, backend=self.name)


class OllamaVision:
    """VLM extraction. mode='caption': caption + transcribed text. mode='structured': label/value pairs,
    checkbox states and marks, which preserves the label->value binding OCR loses."""

    is_stub = False

    def __init__(self, client, model: str, think: bool | None = False, mode: str = "caption"):
        if mode not in ("caption", "structured"):
            raise ValueError("mode must be 'caption' or 'structured'")
        self.client, self.model, self.think, self.mode = client, model, think, mode
        self.name = f"ollama:{model}" + (":structured" if mode == "structured" else "")

    def describe(self, path: str) -> VisionResult:
        import time

        t0 = time.perf_counter()
        raw, st = self.client.chat_full(
            self.model, [{"role": "user", "content": STRUCTURED_PROMPT if self.mode == "structured" else VISION_PROMPT}],
            images=[image_to_b64(path)], temperature=0.0, think=self.think, num_ctx=4096)
        r = parse_vision_json(raw)
        r.latency_s, r.backend = time.perf_counter() - t0, self.name
        r.tokens = int(st.get("prompt_tokens", 0)) + int(st.get("output_tokens", 0))
        return r


class CombinedVision:
    """Run both a VLM and OCR on every image and keep the union of their text. The VLM understands layout, logos and
    charts; OCR is exact on printed words. Each catches things the other misses (e.g. OCR drops stylised tool names
    that the VLM reads, while the VLM can misspell what OCR gets right). Slower than either alone, but the result is
    cached per image, so the cost is paid once."""

    is_stub = False

    def __init__(self, ocr, vlm):
        self.ocr, self.vlm = ocr, vlm
        self.name = f"both({ocr.name}+{vlm.name})"

    @staticmethod
    def _key(line: str) -> str:
        import re

        return re.sub(r"[^a-z0-9]+", " ", line.lower()).strip()

    def describe(self, path: str) -> VisionResult:
        v = o = None
        err = None
        try:
            v = self.vlm.describe(path)
        except Exception as e:  # noqa: BLE001
            err = e
        try:
            o = self.ocr.describe(path)
        except Exception as e:  # noqa: BLE001
            err = err or e
        if v is None and o is None:
            raise err  # type: ignore[misc]
        partial = (v is None) or (o is None)
        v, o = v or VisionResult(), o or VisionResult()
        lines = [ln for ln in v.ocr_text.splitlines() if ln.strip()]
        seen = {self._key(x) for x in lines + v.caption.splitlines()}
        lines += [ln for ln in o.ocr_text.splitlines() if self._key(ln) and self._key(ln) not in seen]
        return VisionResult(
            caption=v.caption, ocr_text="\n".join(lines), latency_s=v.latency_s + o.latency_s, tokens=v.tokens,
            backend=self.name, parsed=v.parsed,
            # One half failed: use what we got now, but flag it so the cache does not freeze a half-result.
            error=f"only one reader worked: {err}" if partial else "",
        )


class RoutedVision:
    """Cheap-first routing: run OCR; if the image is text-dense (>= min_words words) keep the OCR result,
    otherwise escalate to the VLM. ``min_words`` is a hypothesis to be tuned on measured accuracy/latency
    (see `eval vision-ablate`), not a validated constant."""

    def __init__(self, fast, slow, min_words: int = 40):
        self.fast, self.slow, self.min_words = fast, slow, min_words
        self.name = f"routed({fast.name}->{slow.name},min_words={min_words})"

    def describe(self, path: str) -> VisionResult:
        r = self.fast.describe(path)
        if len(r.ocr_text.split()) >= self.min_words:
            r.backend = self.fast.name
            return r
        s = self.slow.describe(path)
        s.latency_s += r.latency_s  # the probe is part of the cost of routing
        s.backend = self.slow.name
        return s


class CachedVision:
    """Wraps any backend with a JSON cache keyed by (backend, sha1 of image bytes)."""

    def __init__(self, backend, cache_path: Path):
        self.backend = backend
        self.name = backend.name
        self.cache_path = Path(cache_path)
        self._cache: dict[str, dict] = {}
        if self.cache_path.exists():
            self._cache = json.loads(self.cache_path.read_text(encoding="utf-8"))

    def describe(self, path: str) -> VisionResult:
        key = self.name + ":" + hashlib.sha1(Path(path).read_bytes()).hexdigest()
        hit = self._cache.get(key)
        if hit and not hit.get("error") and (hit.get("caption") or hit.get("ocr_text")):
            return VisionResult(**hit)
        # Empty or failed results are never trusted or stored: a model that was down or out of memory once must not
        # leave an image permanently unreadable. (Older caches may contain such entries; they are simply re-run.)
        res = self.backend.describe(path)
        if not res.error and (res.caption or res.ocr_text):
            self._cache[key] = asdict(res)
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(json.dumps(self._cache), encoding="utf-8")
        return res


def describe_images(docs, backend, progress=None) -> dict[str, VisionResult]:
    """Run the backend over every distinct image in the parsed documents."""
    paths = sorted({b.image_path for d in docs for b in d.blocks if b.type == "image" and b.image_path})
    out: dict[str, VisionResult] = {}
    for i, p in enumerate(paths, 1):
        try:
            out[p] = backend.describe(p)
        except Exception as exc:  # noqa: BLE001 - one bad image must not kill ingestion
            print(f"  [vision] {Path(p).name}: {exc}")
            out[p] = VisionResult(error=f"{type(exc).__name__}: {str(exc)[:200]}")
        if progress:
            progress(i, len(paths), p)
    return out
