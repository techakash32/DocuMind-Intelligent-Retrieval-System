"""Command line interface:  python -m documind <command>"""
from __future__ import annotations

import json
from pathlib import Path

import click

from documind.config import get_settings

# Hugging Face repo that open_clip downloads for ViT-B-32 / laion2b_s34b_b79k (the `--embedders real` CLIP).
OPEN_CLIP_HF_REPO = "laion/CLIP-ViT-B-32-laion2B-s34B-b79K"


def _vision_backend(kind: str, s):
    from documind.ingest.vision import NullVision, OllamaVision, TesseractVision
    from documind.llm import OllamaClient

    from documind.ingest.vision import RoutedVision

    client = OllamaClient(s.ollama_host)
    if kind in ("ollama", "vlm"):
        return OllamaVision(client, s.vision_model)
    if kind == "vlm-structured":
        return OllamaVision(client, s.vision_model, mode="structured")
    if kind == "routed":
        return RoutedVision(TesseractVision(), OllamaVision(client, s.vision_model, mode="structured"))
    if kind == "tesseract":
        return TesseractVision()
    return NullVision()


_OVR: dict = {}


def _set_ovr(key):
    def cb(ctx, param, value):
        if value is not None:
            _OVR[key] = value
        return value
    return cb


@click.group()
def main():
    """DocuMind: multimodal RAG with systematic failure analysis."""


# ----------------------------------------------------------------------------- doctor
@main.command()
@click.option("--quiet", is_flag=True, help="print only failures; exit 1 if any (used as the container healthcheck)")
def doctor(quiet):
    """Check Ollama connectivity, your models, and whether the vision model can read images."""
    from documind.llm import OllamaClient, OllamaError

    s = get_settings()
    c = OllamaClient(s.ollama_host)
    failed = False

    def say(tag, msg):
        nonlocal failed
        failed |= tag == "FAIL"
        if not quiet or tag == "FAIL":
            click.echo(f"[{tag}] {msg}")

    try:
        have = c.list_models()
    except OllamaError as e:
        say("FAIL", f"{e} (start Ollama; it runs as a tray app on Windows)")
        raise SystemExit(1)
    say("ok", f"Ollama reachable at {s.ollama_host}; models: {', '.join(have)}")
    for role, m in (("answer model", s.llm_model), ("vision model", s.vision_model)):
        if m not in have:
            say("FAIL", f"{role} '{m}' not installed. Run: ollama pull {m}")
            continue
        caps = c.capabilities(m)
        say("ok", f"{role} '{m}' capabilities: {', '.join(caps) or 'unknown'}")
        if role == "vision model" and "vision" not in caps:
            say("FAIL", "this model does not report 'vision'; image extraction will not work. Set OLLAMA_VISION_MODEL.")
    for mod, why, required in (("sentence_transformers", "dense text + CLIP", True), ("open_clip", "open_clip ViT-B-32 (--embedders real)", False),
                               ("pytesseract", "OCR backend", False), ("pymupdf", "PDF parsing", True)):
        try:
            __import__(mod)
            say("ok", mod)
        except ImportError:
            say("FAIL" if required else "--", f"{mod} not installed: {why}")
    raise SystemExit(1 if failed else 0)


# ----------------------------------------------------------------------------- ingest
@main.command("canary")
@click.option("--embedders", type=click.Choice(["real", "stub"]), default=None, expose_value=False, callback=_set_ovr("embedders"))
@click.option("--text-model", default=None, expose_value=False, callback=_set_ovr("text_model"))
@click.option("--embedder", "text_kind", type=click.Choice(["st", "hash"]), default="st", show_default=True)
@click.option("--clip", "clip_kind", type=click.Choice(["clip", "openclip", "stub", "none"]), default="clip", show_default=True)
@click.option("--vision", "vision_kind", type=click.Choice(["ollama", "vlm", "vlm-structured", "routed", "tesseract", "none"]), default="vlm-structured", show_default=True)
@click.option("--llm", type=click.Choice(["ollama", "extractive", "none"]), default="ollama", show_default=True)
@click.option("--judge-model", default=None, help="also canary the judge with this model")
@click.option("--index-dir", type=click.Path(path_type=Path), default=None, help="existing index: verify its dimensions/embedder against the current models")
@click.option("--out", type=click.Path(path_type=Path), default=Path("canary"), show_default=True)
def canary_cmd(text_kind, clip_kind, vision_kind, llm, judge_model, index_dir, out):
    """First contact with REAL models: dims, CLIP preprocessing, fusion edge cases, VLM JSON, citation format, judge labels, timing.
    Uses its own fixed corpus under --out; never reads bench/ or touches the test ledger. A pass is the first precondition of the dev run."""
    from documind.canary import run_canary
    from documind.embedding import make_clip_embedder, make_text_embedder
    from documind.evaluation.judge import Judge
    from documind.index import HybridIndex
    from documind.ingest.parsers import parse_corpus
    from documind.ingest.pipeline import build_index
    from documind.ingest.vision import describe_images
    from documind.llm import OllamaClient
    from documind.pipeline import DocuMind
    from documind.retrieval.retriever import Retriever

    s = get_settings()
    emb = _OVR.get("embedders")
    if emb == "real":
        text_kind, clip_kind = "st", "openclip"
    elif emb == "stub":
        text_kind, clip_kind = "hash", "stub"
    if _OVR.get("text_model"):
        s.embedding_model = _OVR["text_model"]
    te, ce = make_text_embedder(text_kind, s.embedding_model), make_clip_embedder(clip_kind, s.clip_model)
    vb = _vision_backend(vision_kind, s)
    index = HybridIndex.load(index_dir) if index_dir else None
    client = OllamaClient(s.ollama_host)

    def factory(corpus):
        docs = parse_corpus(corpus)
        vis = describe_images(docs, vb) if vision_kind != "none" else {}
        ix = build_index(docs, "layout", te, ce, vis)
        from documind.guardrail import EvidenceGate

        mk = lambda gate: DocuMind(ix, Retriever(ix, te, ce), llm=client if llm == "ollama" else None, llm_model=s.llm_model, gate=gate,
                                   use_extractive=(llm == "extractive"), num_ctx=s.num_ctx)
        normal, open_ = mk(EvidenceGate()), mk(EvidenceGate.permissive())

        def ask(q, permissive=False):
            a, _ = (open_ if permissive else normal).ask(q, k=5)
            return a.answer, len(a.context_ids), a.abstained

        def smoke(root):  # canary traces -> the real writers -> the real report builder
            from documind.evaluation.smoke import report_smoke

            return report_smoke(normal, ix, vis, root, _meta(te, ce, vb, "layout", 5, s.llm_model if llm == "ollama" else "extractive-baseline"))
        ask.smoke = smoke
        return ask

    rep = run_canary(te, ce, vb if vision_kind != "none" else None, factory if llm != "none" else None,
                     Judge(client, judge_model, s.num_ctx) if judge_model else None, out, index,
                     models={"text": te.name, "clip": getattr(ce, "name", None), "vision": getattr(vb, "name", "none"), "llm": llm,
                             "stub": bool(getattr(te, "is_stub", False) or getattr(ce, "is_stub", False) or llm == "extractive")})
    for c in rep["checks"]:
        click.echo(f"[{'ok' if c['ok'] else 'FAIL'}] {c['name']:26s} {c['seconds']:6.2f}s  {c['message']}")
    if not rep["passed"]:
        from documind.canary import RUNBOOK

        click.echo("\nRUNBOOK (also in PHASE5.md):")
        for c in rep["checks"]:
            if not c["ok"]:
                click.echo(f"  {c['name']}: {RUNBOOK.get(c['name'], 'no runbook entry: add one to documind/canary.py RUNBOOK')}")
        click.echo("Prompt/parser fixes must land BEFORE `bench seal`; the order is canary -> lock-models -> dev run -> seal -> test.")
    click.echo("\nCANARY " + ("PASSED" if rep["passed"] else "FAILED: fix the failures above before the dev run"))
    raise SystemExit(0 if rep["passed"] else 1)


@main.command("gate-check")
def gate_check():
    """List what stands between you and the one test pass (exit 1 while the real-model gate is closed)."""
    from documind.evaluation.real_gate import check_real_gate

    p = check_real_gate(bench_files=[Path("data/synth/benchmark.jsonl"), Path("data/synth/paraphrase_hard.jsonl")])
    if p:
        click.echo("REAL-MODEL GATE: CLOSED")
        for x in p:
            click.echo("  - " + x)
        click.echo("\nNo further tooling is added until this gate opens. The next action is to run, not to build.")
        raise SystemExit(1)
    click.echo("REAL-MODEL GATE: OPEN. Run the single test pass.")


@main.command("lock-models")
@click.option("--out", type=click.Path(path_type=Path), default=Path("models.lock.json"), show_default=True)
def lock_models_cmd(out):
    """Record the Hugging Face commit hashes of the models in your local cache into models.lock.json."""
    from documind.evaluation.real_gate import canary_state
    from documind.models_lock import lock_models

    cs = canary_state()
    if not (cs["passed"] and cs["real"]):
        raise SystemExit("REFUSING: lock-models runs AFTER a passing REAL canary (and before `bench seal`). Run `documind canary --embedders real ...` first; the models must also be in your local cache.")
    s = get_settings()
    # Lock the models a REAL run actually loads: `--embedders real` uses open_clip (LAION weights), not s.clip_model
    # (sentence-transformers' clip-ViT-B-32), which a real run never downloads.
    names = [s.embedding_model, OPEN_CLIP_HF_REPO] + ([_OVR["text_model"]] if _OVR.get("text_model") else [])
    try:
        lock = lock_models(names, out)
    except Exception as e:  # noqa: BLE001
        raise SystemExit(f"Could not resolve local revisions ({e}). Run an eval once so the models are cached, then retry.")
    click.echo(json.dumps(lock, indent=2))


@main.command()
@click.argument("path", type=click.Path(exists=True, path_type=Path))
@click.option("--index-dir", default=None)
@click.option("--strategy", type=click.Choice(["fixed", "semantic", "layout"]), default="layout", show_default=True)
@click.option("--embedder", "text_kind", type=click.Choice(["st", "hash"]), default="st", show_default=True)
@click.option("--clip", "clip_kind", type=click.Choice(["clip", "openclip", "stub", "none"]), default="clip", show_default=True)
@click.option("--vision", "vision_kind", type=click.Choice(["ollama", "vlm", "vlm-structured", "routed", "tesseract", "none"]), default="ollama", show_default=True)
def ingest(path, index_dir, strategy, text_kind, clip_kind, vision_kind):
    """Parse, caption/OCR images, chunk, embed and index PATH (file or folder)."""
    from documind.ingest.pipeline import ingest_path
    from documind.ingest.vision import CachedVision

    s = get_settings()
    idx = Path(index_dir or s.index_dir)
    vb = _vision_backend(vision_kind, s)
    vb = CachedVision(vb, idx / "vision_cache.json") if vision_kind != "none" else vb
    ingest_path(path, idx, strategy, text_kind, s.embedding_model, clip_kind, s.clip_model, vb, log=click.echo)


# --------------------------------------------------------------------------------- ask
@main.command()
@click.argument("question")
@click.option("--index-dir", default=None)
@click.option("-k", default=5, show_default=True)
@click.option("--llm", type=click.Choice(["ollama", "extractive"]), default="ollama")
@click.option("--attach-images", is_flag=True, help="Send retrieved images to the vision model when answering.")
@click.option("--strict", is_flag=True, help="Abstain if the answer contains values not found in the context.")
@click.option("--trace", is_flag=True, help="Show retrieval details.")
def ask(question, index_dir, k, llm, attach_images, strict, trace):
    """Ask a question against the index."""
    from documind.pipeline import DocuMind

    dm = DocuMind.load(index_dir, use_extractive=(llm == "extractive"), attach_images=attach_images, strict_postcheck=strict)
    ans, res = dm.ask(question, k=k)
    click.echo(ans.answer)
    if ans.abstained:
        click.echo(f"\n[abstained: {ans.abstain_reason}]")
    for c in ans.citations:
        click.echo(f"  [{c['n']}] {c['label']}")
    for w in ans.warnings:
        click.echo(f"  warning: {w}")
    if trace:
        click.echo(f"\ngate score {ans.gate_score}; features {json.dumps(res.features)}")
        for i, h in enumerate(res.hits[:k], 1):
            click.echo(f"  #{i} {h.chunk.chunk_id} fused={h.score:.4f} ranks={h.channel_ranks}")


@main.command()
@click.option("--host", default="127.0.0.1", show_default=True)
@click.option("--port", default=8000, show_default=True)
def serve(host, port):
    """Run the FastAPI service."""
    import uvicorn

    uvicorn.run("documind.api:app", host=host, port=port)


# ---------------------------------------------------------------------------------- eval
@main.group("bench")
def bench_group():
    """Freeze the dev/test split, write and seal the pre-registration."""


@bench_group.command("split")
@click.option("--benchmark", type=click.Path(exists=True, path_type=Path), default=Path("data/synth/benchmark.jsonl"), show_default=True)
@click.option("--hard", type=click.Path(path_type=Path), default=Path("data/synth/paraphrase_hard.jsonl"), show_default=True)
@click.option("--seed", default=42, show_default=True)
@click.option("--dev-frac", default=0.6, show_default=True)
@click.option("--out", type=click.Path(path_type=Path), default=Path("bench/split_v1.json"), show_default=True)
@click.option("--force", is_flag=True)
def bench_split(benchmark, hard, seed, dev_frac, out, force):
    """Seeded split stratified by (type, anchor presence), bound to the benchmark files' SHA-256."""
    from documind.evaluation.split import freeze_split, read_ledger

    if out.exists() and not force:
        raise SystemExit(f"{out} already exists. Re-freezing voids any pre-registration; pass --force if you really mean it.")
    if read_ledger():
        raise SystemExit("the test ledger is not empty: the test split has already been touched, so a new split would be post hoc")
    d = freeze_split([benchmark] + ([hard] if hard.exists() else []), out, seed, dev_frac)
    click.echo(f"froze {out}: dev {d['counts']['dev']} / test {d['counts']['test']}; split hash {d['split_hash']}")
    for t, c in d["counts_by_type"].items():
        click.echo(f"  {t:20s} dev {c['dev']:3d}  test {c['test']:3d}")
    click.echo(f"Now: git add {out} && git commit -m 'freeze split v1'")


@bench_group.command("revalidate-baselines")
@click.option("--corpus", type=click.Path(exists=True, path_type=Path), default=Path("data/synth/corpus"), show_default=True)
@click.option("--benchmark", type=click.Path(exists=True, path_type=Path), default=Path("data/synth/benchmark.jsonl"), show_default=True)
@click.option("--hard", type=click.Path(exists=True, path_type=Path), default=Path("data/synth/paraphrase_hard.jsonl"), show_default=True)
@click.option("--tag", default="", help="file prefix, e.g. 'extended_' -> baselines/offline_extended_main.json (empty = the files CI uses)")
@click.option("--out", type=click.Path(path_type=Path), default=Path("baselines"), show_default=True)
def revalidate_baselines(corpus, benchmark, hard, tag, out):
    """Regenerate the CI baselines for the CURRENT benchmark composition, bound to its SHA-256. Never prints a numeric delta across different compositions."""
    from documind.evaluation.baselines import composition_diff, make_baseline

    out.mkdir(parents=True, exist_ok=True)
    for name, f in (("main", benchmark), ("hard", hard)):
        b = make_baseline(corpus, f)
        path = out / f"offline_{tag}{name}.json"
        if path.exists():
            old = json.loads(path.read_text(encoding="utf-8"))
            ofp = old.get("fingerprint")
            if not ofp:
                click.echo(f"{path.name}: previous baseline had NO fingerprint (it could have been compared against any composition); replacing.")
            elif ofp["sha256"] == b["fingerprint"]["sha256"]:
                d = {k: 100 * (b["overall"][k]["mean"] - old["overall"][k]["mean"]) for k in ("hit", "complete", "doc_hit")}
                click.echo(f"{path.name}: SAME composition; delta " + ", ".join(f"{k} {v:+.1f} pts" for k, v in d.items()))
            else:
                click.echo(f"{path.name}: DIFFERENT composition ({'; '.join(composition_diff(ofp, b['fingerprint']))}); numbers are NOT comparable, so no delta is shown.")
        path.write_text(json.dumps(b, indent=1), encoding="utf-8")
        click.echo(f"wrote {path} ({b['fingerprint']['n']} queries, sha {b['fingerprint']['sha256'][:12]}): hit {100 * b['overall']['hit']['mean']:.1f}%")


@bench_group.command("power")
@click.option("--split-file", type=click.Path(exists=True, path_type=Path), default=Path("bench/split_v1.json"), show_default=True)
@click.option("--benchmark", type=click.Path(exists=True, path_type=Path), default=Path("data/synth/benchmark.jsonl"), show_default=True)
@click.option("--hard", type=click.Path(exists=True, path_type=Path), default=Path("data/synth/paraphrase_hard.jsonl"), show_default=True)
@click.option("--out", type=click.Path(path_type=Path), default=Path("bench/power.json"), show_default=True)
@click.option("--judge-n", default=60, show_default=True)
@click.option("--allow-underpowered", "allow", multiple=True, help="H2='reason'  (recorded in the pre-registration; required for every underpowered hypothesis before sealing)")
@click.option("--planning-effect", "planning", multiple=True, help="H1=0.25  (ASSUMED true effect used for power; fix it before seeing real data)")
def bench_power(split_file, benchmark, hard, out, judge_n, allow, planning):
    """Run AFTER `bench split`, BEFORE `prereg-write`/`seal`: what can each hypothesis's n actually decide?"""
    from documind.evaluation.power import power_table
    from documind.evaluation.split import load_with_split
    from documind.evaluation.vision_eval import gradable_items, image_kind

    qs = [q for q in load_with_split([benchmark, hard], split_file) if q.split == "dev"]
    ans = [q for q in qs if q.answerable]
    counts = {"n_hard": sum(q.group == "paraphrase_hard" for q in ans), "n_visual": sum(q.group == "visual_only" for q in ans),
              "n_chart": sum(1 for _, img, _ in gradable_items(ans) if image_kind(img) == "chart"),
              "n_unans": len(qs) - len(ans), "n_ans": len(ans), "n_judge": judge_n}
    plan = {k: float(v) for k, v in (x.split("=", 1) for x in planning)}
    rows = power_table(counts, plan)
    allowances = {}
    if out.exists():
        allowances = json.loads(out.read_text(encoding="utf-8")).get("allowances", {})
    allowances.update({k: v for k, v in (x.split("=", 1) for x in allow)})
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"counts": counts, "rows": rows, "allowances": allowances, "planning": plan}, indent=1), encoding="utf-8")
    click.echo(f"{'id':4s} {'n':>3s} {'power@min':>9s} {'power@plan':>10s}  powered  allowance")
    f = lambda x: "   -  " if x is None else f"{100 * x:5.0f}%"
    for r in rows:
        click.echo(f"{r['id']:4s} {r['n']:3d} {f(r['power_at_min']):>9s} {f(r['power_at_planning']):>10s}  {'yes' if r['powered'] else 'NO ':7s}  {allowances.get(r['id'], '')}")
    missing = [r["id"] for r in rows if not r["powered"] and r["id"] not in allowances]
    if missing:
        click.echo(f"\nUNDERPOWERED without a recorded reason: {', '.join(missing)}. `bench seal` will refuse. Either change the bar/n (more queries, a larger effect, a descriptive framing), or accept it explicitly:\n"
                   + "  " + " ".join(f"--allow-underpowered {m}='<why this is acceptable>'" for m in missing))


@bench_group.command("prereg-write")
@click.option("--split-file", type=click.Path(exists=True, path_type=Path), default=Path("bench/split_v1.json"), show_default=True)
@click.option("--power-file", type=click.Path(path_type=Path), default=Path("bench/power.json"), show_default=True)
@click.option("--out", type=click.Path(path_type=Path), default=Path("PHASE3_PREREG.md"), show_default=True)
def prereg_write(split_file, power_file, out):
    """Render the pre-registration (hypotheses, rules, power, allowances, sealed sentences) from code."""
    from documind.evaluation.prereg import render_prereg
    from documind.evaluation.split import load_split

    if not power_file.exists():
        raise SystemExit("run `bench power` first: the power table must be computed (and underpowered hypotheses addressed) before the pre-registration is written")
    pw = json.loads(power_file.read_text(encoding="utf-8"))
    out.write_text(render_prereg(load_split(split_file), pw["rows"], pw["allowances"]), encoding="utf-8")
    click.echo(f"wrote {out}. Review it, commit it, THEN run `bench seal`.")


@bench_group.command("seal")
@click.option("--prereg", type=click.Path(exists=True, path_type=Path), default=Path("PHASE3_PREREG.md"), show_default=True)
@click.option("--split-file", type=click.Path(exists=True, path_type=Path), default=Path("bench/split_v1.json"), show_default=True)
@click.option("--power-file", type=click.Path(path_type=Path), default=Path("bench/power.json"), show_default=True)
@click.option("--out", type=click.Path(path_type=Path), default=Path("bench/prereg.lock.json"), show_default=True)
def seal(prereg, split_file, power_file, out):
    """Hash the pre-registration, split and benchmark files; record the split's git blob hash. Refuses if the test split was touched or an underpowered hypothesis has no recorded reason."""
    import datetime

    from documind.evaluation.prereg import clause_block
    from documind.evaluation.prompt_seal import current_prompt_hashes
    from documind.evaluation.real_gate import seal_facts
    from documind.evaluation.split import git_blob_hash, load_split, read_ledger, sha256_file

    if read_ledger():
        raise SystemExit("cannot seal: the test split has already been touched (see bench/test_runs.jsonl)")
    if not power_file.exists():
        raise SystemExit("cannot seal: run `bench power` first")
    pw = json.loads(power_file.read_text(encoding="utf-8"))
    bad = [r["id"] for r in pw["rows"] if not r["powered"] and r["id"] not in pw["allowances"]]
    if bad:
        raise SystemExit(f"cannot seal: {', '.join(bad)} underpowered with no recorded reason (see `bench power --allow-underpowered`)")
    if clause_block() not in Path(prereg).read_text(encoding="utf-8"):
        raise SystemExit("cannot seal: the pre-registration does not contain the current sentences; re-run `bench prereg-write`")
    sp = load_split(split_file)
    try:
        import subprocess

        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception:  # noqa: BLE001
        commit = ""
    doc = {"sealed_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"), "prereg_sha256": sha256_file(prereg),
           "split_hash": sp["split_hash"], "split_git_blob": git_blob_hash(split_file), "power_git_blob": git_blob_hash(power_file),
           "benchmark_files": sp["benchmark_files"], "git_commit": commit, "allowances": pw["allowances"],
           "prompt_hashes": current_prompt_hashes(), **seal_facts()}
    out.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    click.echo(f"sealed {out} (split blob {doc['split_git_blob'][:10]}; {len(doc['prompt_hashes'])} prompt/decoding hashes). From here: run test ONCE. Commit {out} now.")
    click.echo("prompt hashes sealed: " + ", ".join(sorted(doc["prompt_hashes"])) + ". Editing any of these prompts (or the decoding seed) after this point makes `report build` / `gate-check` / `eval run --split test` refuse.")
    for cond, msg in ((doc["model_lock_sha256"], "`lock-models` has not run: the seal does not cover the model revisions"),
                      (doc["canary"]["passed"] and doc["canary"]["real"] and doc["canary"]["smoke"], "there is no passing REAL canary (with the report-build smoke)"),
                      (doc["real_dev_run"], "there is no real-model dev run")):
        if not cond:
            click.echo(f"WARNING: {msg}. `gate-check` will stay CLOSED; fix it and re-run `bench seal` (allowed until the test set is touched).")


@main.group("report")
def report_group():
    """Generate the portfolio summary from run artifacts."""


@report_group.command("build")
@click.option("--runs", type=click.Path(exists=True, path_type=Path), default=Path("reports"), show_default=True)
@click.option("--prereg", type=click.Path(path_type=Path), default=Path("PHASE3_PREREG.md"), show_default=True)
@click.option("--seal", "seal_path", type=click.Path(path_type=Path), default=Path("bench/prereg.lock.json"), show_default=True)
@click.option("--split-file", type=click.Path(path_type=Path), default=Path("bench/split_v1.json"), show_default=True)
@click.option("--benchmark-dir", type=click.Path(path_type=Path), default=Path("data/synth"), show_default=True)
@click.option("--out", type=click.Path(path_type=Path), default=Path("PORTFOLIO.md"), show_default=True)
@click.option("--draft", is_flag=True, help="emit a NOT-RUN skeleton for missing artifacts instead of failing (no pitch, no invented numbers)")
@click.option("--allow-stub", is_flag=True, help="build from stand-in-model runs as a loudly bannered pipeline sample")
@click.option("--exploratory", is_flag=True, help="build despite a pre-registration integrity violation; every verdict is labelled EXPLORATORY")
def report_build(runs, prereg, seal_path, split_file, benchmark_dir, out, draft, allow_stub, exploratory):
    from documind.evaluation.report_build import ReportError, build_portfolio
    from documind.evaluation.split import LEDGER_PATH

    files = [benchmark_dir / "benchmark.jsonl", benchmark_dir / "paraphrase_hard.jsonl"]
    try:
        md = build_portfolio(runs, prereg, seal_path, split_file, LEDGER_PATH, files, allow_stub, draft, exploratory)
    except ReportError as e:
        raise SystemExit(f"REFUSING TO BUILD: {e}")
    out.write_text(md, encoding="utf-8")
    click.echo(f"wrote {out}")


@main.group("eval")
def eval_group():
    """Benchmark, failure analysis, ablations."""


def _out_dir(ctx, param, value):
    if value is not None and str(value).endswith(".json"):  # tolerate `--out reports/v3_real.json`
        click.echo(f"note: --out is a directory of artifacts; using {Path(value).with_suffix('')}/")
        return Path(value).with_suffix("")
    return value


def _common_noout(f):
    """Same options as _common but without --out (the command defines its own)."""
    f = _common(f)
    f.__click_params__ = [p for p in f.__click_params__ if p.name != "out"]
    return f


def _flag_ovr(key):
    def cb(ctx, param, value):
        if value:
            _OVR[key] = value
        return value
    return cb


def _queries(benchmark: Path, split: str = "all", hard: Path | None = None):
    """Load queries with the FROZEN split applied (hash-verified). Only the requested split is returned, so a dev command
    never even runs a test query."""
    from documind.evaluation.benchmark import load_benchmark
    from documind.evaluation.split import SPLIT_PATH, load_with_split

    sf = _OVR.get("split_file")
    hard_path = hard or (Path(benchmark).parent / "paraphrase_hard.jsonl")
    files = [Path(benchmark)] + ([hard_path] if ((_OVR.get("with_hard") or hard) and hard_path.exists()) else [])
    if sf != "none" and Path(sf or SPLIT_PATH).exists():
        qs = load_with_split(files, Path(sf or SPLIT_PATH))
    else:
        qs = [q for f in files for q in load_benchmark(f)]
        if split != "all":
            click.echo("note: no frozen split in use; falling back to the split stored in the benchmark file (NOT pre-registration grade)")
    return [q for q in qs if split == "all" or q.split == split]


def _spend_test(command: str, out, n: int, full: bool, allow: bool = True, exploratory: bool = False):
    from documind.evaluation.split import log_test_touch

    if not allow:
        raise SystemExit(f"{command} on the TEST split spends the held-out set; re-run with --allow-test if that is intended (it is recorded in bench/test_runs.jsonl)")
    log_test_touch(command, str(out), n, full, exploratory=exploratory)
    click.echo(f"[ledger] test split touched by `{command}` ({n} queries)" + (" [EXPLORATORY]" if exploratory else ""))


_split_opt = click.option("--split", "ovr_split", type=click.Choice(["all", "dev", "test"]), default="all", show_default=True)
_allow_test_opt = click.option("--allow-test", is_flag=True, help="permit this command to read the test split (recorded in the ledger)")


def _common(f):
    for opt in reversed([
        click.option("--corpus", type=click.Path(exists=True, path_type=Path), default=Path("data/synth/corpus"), show_default=True),
        click.option("--benchmark", type=click.Path(path_type=Path), default=Path("data/synth/benchmark.jsonl"), show_default=True),
        click.option("--out", type=click.Path(path_type=Path), default=Path("reports/run1"), show_default=True, callback=_out_dir),
        click.option("--embedders", type=click.Choice(["real", "stub"]), default=None, expose_value=False, callback=_set_ovr("embedders"), help="preset: real = sentence-transformers + open_clip; stub = offline stand-ins"),
        click.option("--text-model", default=None, expose_value=False, callback=_set_ovr("text_model"), help="e.g. BAAI/bge-small-en-v1.5"),
        click.option("--embedder", "text_kind", type=click.Choice(["st", "hash"]), default="st", show_default=True),
        click.option("--clip", "clip_kind", type=click.Choice(["clip", "openclip", "stub", "none"]), default="clip", show_default=True),
        click.option("--vision", "vision_kind", type=click.Choice(["ollama", "vlm", "vlm-structured", "routed", "tesseract", "none"]), default="ollama", show_default=True),
        click.option("--strategy", type=click.Choice(["fixed", "semantic", "layout"]), default="layout", show_default=True),
        click.option("-k", default=5, show_default=True),
        click.option("--no-alt", is_flag=True, help="Drop document captions from image chunks (pixel-only retrieval test; pair with --vision none)."),
        click.option("--split-file", default=None, expose_value=False, callback=_set_ovr("split_file"), help="frozen split (default bench/split_v1.json if present; 'none' disables)"),
        click.option("--with-hard", is_flag=True, expose_value=False, callback=_flag_ovr("with_hard"), help="include paraphrase_hard.jsonl next to --benchmark"),
    ]):
        f = opt(f)
    return f


def _prepare(corpus, out, text_kind, clip_kind, vision_kind, log=click.echo):
    from documind.embedding import make_clip_embedder, make_text_embedder
    from documind.ingest.parsers import parse_corpus
    from documind.ingest.vision import CachedVision, describe_images

    s = get_settings()
    emb = _OVR.get("embedders")
    if emb == "real":
        text_kind, clip_kind = "st", "openclip"
    elif emb == "stub":
        text_kind, clip_kind = "hash", "stub"
    if _OVR.get("text_model"):
        s.embedding_model = _OVR["text_model"]
    docs = parse_corpus(corpus, image_dir=out / "images")
    vb = _vision_backend(vision_kind, s)
    if vision_kind != "none":
        vb = CachedVision(vb, out.parent / f"vision_cache_{vb.name.replace(':', '_')}.json")
    n_img = sum(1 for d in docs for b in d.blocks if b.type == "image")
    log(f"{len(docs)} docs, {n_img} images; vision={vb.name}")
    vis = describe_images(docs, vb) if n_img else {}
    te, ce = make_text_embedder(text_kind, s.embedding_model), make_clip_embedder(clip_kind, s.clip_model)
    return docs, vis, te, ce, vb, s


def _load_retriever_config(path):
    from documind.retrieval.retriever import RetrieverConfig

    if not path:
        return None
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    if "selected" in d:  # fusion_tuned.json: use the pre-registered selection
        return RetrieverConfig.from_json(d[d["selected"]]["final_config"])
    return RetrieverConfig.from_json(d)


def _meta(te, ce, vb, strategy, k, llm="retrieval-only"):
    from documind.models_lock import load_lock

    return {"model_revisions": load_lock(), "text_embedder": te.name, "clip_embedder": getattr(ce, "name", None), "vision": vb.name, "strategy": strategy, "k": k, "llm": llm,
            "stub_models": bool(getattr(te, "is_stub", False) or getattr(ce, "is_stub", False))}


@eval_group.command("make-corpus")
@click.option("--out", type=click.Path(path_type=Path), default=Path("data/synth"), show_default=True)
@click.option("--seed", default=7, show_default=True)
@click.option("--hard-systems", default=5, show_default=True, type=click.IntRange(1, 8), help="systems paraphrased in the hard split (8 = all; more queries = more statistical power)")
@click.option("--hard-tables", default=15, show_default=True, type=click.IntRange(1, 20), help="table-lookup queries paraphrased in the hard split")
@click.option("--hard-forms", default=5, show_default=True, type=click.IntRange(1, 12), help="approval forms (3 visual-only queries each)")
@click.option("--hard-charts", default=5, show_default=True, type=click.IntRange(1, 12), help="labelled-bar charts (1 visual-only query each)")
def make_corpus(out, seed, hard_systems, hard_tables, hard_forms, hard_charts):
    """Generate the synthetic corpus + 200-query benchmark (deterministic)."""
    from documind.evaluation.synth import generate
    from documind.evaluation.synth_hard import generate_hard

    click.echo(json.dumps(generate(out, seed)))
    click.echo(json.dumps(generate_hard(out, seed, hard_systems, hard_tables, hard_forms, hard_charts)))


@eval_group.command("validate")
@click.option("--corpus", type=click.Path(exists=True, path_type=Path), default=Path("data/synth/corpus"))
@click.option("--benchmark", type=click.Path(exists=True, path_type=Path), default=Path("data/synth/benchmark.jsonl"))
def validate(corpus, benchmark):
    """Check every gold quote resolves to exactly one place in the parsed corpus."""
    from documind.evaluation.benchmark import load_benchmark, summarize, validate_benchmark
    from documind.ingest.parsers import parse_corpus

    qs = load_benchmark(benchmark)
    docs = parse_corpus(corpus)
    probs = validate_benchmark(qs, {d.doc_id: d.text for d in docs}, {Path(b.image_path).name for d in docs for b in d.blocks if b.type == "image"})
    click.echo(json.dumps(summarize(qs)))
    if probs:
        raise SystemExit("\n".join(probs[:25]) + f"\n{len(probs)} problem(s)")
    click.echo("benchmark OK")


@eval_group.command("run")
@_common
@click.option("--llm", type=click.Choice(["none", "ollama", "extractive"]), default="none", show_default=True, help="'none' = retrieval-only (fast).")
@click.option("--split", type=click.Choice(["all", "dev", "test"]), default="all", show_default=True)
@click.option("--limit", type=int, default=None)
@click.option("--full", is_flag=True, help="ignore --limit (run every query)")
@click.option("--attach-images", is_flag=True)
@click.option("--strict", is_flag=True)
@click.option("--archive", default=None, help="also copy the run's artifacts to results/<UTC timestamp>_<tag>/")
@click.option("--config", "config_path", type=click.Path(exists=True, path_type=Path), default=None, help="tuned fusion config (reports/fusion_tuned.json)")
@click.option("--gate", "gate_path", type=click.Path(exists=True, path_type=Path), default=None, help="calibrated gate.json (default: <out>/gate.json)")
@click.option("--exploratory", is_flag=True, help="override the refusal of a SECOND test touch (recorded in the ledger; everything built from it is labelled EXPLORATORY)")
@_allow_test_opt
def run(corpus, benchmark, out, text_kind, clip_kind, vision_kind, strategy, k, no_alt, llm, split, limit, full, attach_images, strict, archive, config_path, gate_path, allow_test, exploratory):
    """Run the benchmark and write traces, analysis.json, report.md and dashboard.html."""
    from documind.evaluation.report import build_report
    from documind.evaluation.runner import RunAborted, run_benchmark
    from documind.evaluation.runs import write_run_artifacts
    from documind.guardrail import EvidenceGate
    from documind.ingest.pipeline import build_index
    from documind.llm import OllamaClient
    from documind.pipeline import DocuMind
    from documind.retrieval.retriever import Retriever

    out.mkdir(parents=True, exist_ok=True)
    docs, vis, te, ce, vb, s = _prepare(corpus, out, text_kind, clip_kind, vision_kind)
    index = build_index(docs, strategy, te, ce, vis, use_alt=not no_alt)
    qs = _queries(benchmark, split)  # ONLY the requested split is run
    if limit and not full:
        qs = qs[:limit]
    cfg = _load_retriever_config(config_path)
    stub = bool(getattr(te, "is_stub", False) or getattr(ce, "is_stub", False))
    resuming = (out / "traces.jsonl").exists()
    touches_test = split == "test" or (split == "all" and any(q.split == "test" for q in qs))
    if split == "all" and touches_test and not (allow_test or exploratory):
        raise SystemExit("`--split all` includes the TEST queries and would spend the held-out set without the ledger noticing. Use --split dev, or --split test for THE pass.")
    if split == "test":
        from documind.evaluation.prompt_seal import mismatches, sealed_hashes
        from documind.evaluation.split import read_ledger, test_pass_refusal

        why = test_pass_refusal(out, read_ledger(), resuming)
        if why and not exploratory:
            raise SystemExit("REFUSING: " + why)
        sealed = sealed_hashes()
        if sealed is not None and (mm := mismatches(sealed)) and not exploratory:
            raise SystemExit("REFUSING: a prompt or decoding option changed after the seal:\n  - " + "\n  - ".join(mm) + "\nRestore it, or re-seal BEFORE the test pass (only possible while the test set is untouched).")
        vfail = sum(1 for v in vis.values() if getattr(v, "error", ""))
        if vfail:
            raise SystemExit(f"REFUSING: vision extraction failed for {vfail} image(s) (see the [vision] lines above); the test pass would run on a degraded index. Fix it and re-run: the test set is not spent.")
        if not resuming and not stub:
            from documind.evaluation.real_gate import check_real_gate

            problems = check_real_gate(bench_files=[benchmark, benchmark.parent / "paraphrase_hard.jsonl"], allow_spent=bool(why) and exploratory)
            if problems:
                raise SystemExit("THE REAL-MODEL GATE IS CLOSED; the one test pass is not spent. Missing:\n  - " + "\n  - ".join(problems) + "\nThe next action is to run, not to build.")
    if touches_test and not resuming:  # a fresh pass spends the test set
        _spend_test("eval run", out, len(qs), full=(split == "test" and llm != "none" and not (limit and not full)), allow=True, exploratory=exploratory or (split == "all"))
    dm = DocuMind(index, Retriever(index, te, ce, cfg), llm=OllamaClient(s.ollama_host) if llm == "ollama" else None, llm_model=s.llm_model,
                  gate=EvidenceGate.load(gate_path or out / "gate.json"), strict_postcheck=strict, attach_images=attach_images,
                  vision_model=s.vision_model, use_extractive=(llm == "extractive"), num_ctx=s.num_ctx)
    click.echo(f"Running {len(qs)} queries ({'full' if llm != 'none' else 'retrieval-only'}) ...")
    failures: list[dict] = []
    try:
        recs = run_benchmark(qs, dm, out / "traces.jsonl", k=k, generate=(llm != "none"), log=click.echo, failures=failures)
    except RunAborted as e:
        raise SystemExit(f"RUN ABORTED: {e}")
    meta = _meta(te, ce, vb, strategy, k, {"none": "retrieval-only", "ollama": s.llm_model, "extractive": "extractive-baseline"}[llm])
    meta["retriever_config"] = dm.retriever.config.label()
    meta["gate"] = str(gate_path or out / "gate.json")
    sf = Path(_OVR.get("split_file") or "bench/split_v1.json")
    if _OVR.get("split_file") != "none" and sf.exists():
        meta["split_hash"] = json.loads(sf.read_text(encoding="utf-8"))["split_hash"]
    write_run_artifacts(out, recs, qs, index, vis, meta, split, failures, exploratory=exploratory)
    md, hp = build_report(out)
    click.echo(f"Wrote {md} and {hp}")
    if archive:
        import datetime
        import shutil
        import subprocess

        dest = Path("results") / f"{datetime.datetime.now(datetime.timezone.utc):%Y%m%dT%H%M%SZ}_{archive}"
        dest.mkdir(parents=True, exist_ok=True)
        for f in ("analysis.json", "run_meta.json", "report.md", "dashboard.html", "gate_report.json", "chunking.json", "fusion.json", "fusion_matrix.json"):
            if (out / f).exists():
                shutil.copy(out / f, dest / f)
        try:
            commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5).stdout.strip()
        except Exception:  # noqa: BLE001
            commit = ""
        (dest / "provenance.json").write_text(json.dumps({"git_commit": commit, "args": {"strategy": strategy, "k": k, "split": split, "llm": llm, "limit": limit}}, indent=1), encoding="utf-8")
        click.echo(f"Archived to {dest}")
    nv = sum(1 for v in vis.values() if not getattr(v, "parsed", True))
    if nv:
        click.echo(f"WARNING: the VLM reply was not valid JSON for {nv} image(s) (raw text used as the caption); recorded in run_meta.json as vision_unparsed.")
    if failures:
        click.echo(f"\nINCOMPLETE RUN: {len(failures)} of {len(qs)} queries FAILED (see {out / 'failures.jsonl'}); analysis.json is marked incomplete and `report build` will not build a final report from it.\n"
                   "Re-run the SAME command to retry only the failed queries (resume skips completed traces and re-attempts failed ones).")
        raise SystemExit(2)


@eval_group.command("ablate")
@_common
@_split_opt
@_allow_test_opt
def ablate(corpus, benchmark, out, text_kind, clip_kind, vision_kind, strategy, k, no_alt, ovr_split, allow_test):
    """Chunking ablation (fixed/semantic/layout) and fusion/channel ablation. Retrieval-only."""
    from documind.evaluation.ablations import chunking_ablation, fusion_ablation
    from documind.evaluation.benchmark import load_benchmark
    from documind.ingest.pipeline import build_index

    out.mkdir(parents=True, exist_ok=True)
    docs, vis, te, ce, vb, s = _prepare(corpus, out, text_kind, clip_kind, vision_kind)
    qs = _queries(benchmark, ovr_split)
    if ovr_split == "test":
        _spend_test("eval ablate", out, len(qs), False, allow_test)
    click.echo("Chunking ablation:")
    (out / "chunking.json").write_text(json.dumps(chunking_ablation(docs, vis, qs, te, ce, k=k, log=click.echo, use_alt=not no_alt), indent=1), encoding="utf-8")
    click.echo(f"Fusion ablation (chunking={strategy}):")
    ix = build_index(docs, strategy, te, ce, vis, use_alt=not no_alt)
    (out / "fusion.json").write_text(json.dumps(fusion_ablation(ix, te, ce, qs, k=k, log=click.echo), indent=1), encoding="utf-8")


@eval_group.command("vision-ablate")
@click.option("--corpus", type=click.Path(exists=True, path_type=Path), default=Path("data/synth/corpus"), show_default=True)
@click.option("--benchmark", type=click.Path(exists=True, path_type=Path), default=Path("data/synth/benchmark.jsonl"), show_default=True)
@click.option("--hard", type=click.Path(path_type=Path), default=Path("data/synth/paraphrase_hard.jsonl"), show_default=True)
@click.option("--backends", default="tesseract,vlm,vlm-structured,routed", show_default=True, help="comma-separated; Ollama-based ones are skipped if Ollama is unreachable")
@click.option("--out", type=click.Path(path_type=Path), default=Path("reports/vision"), show_default=True)
@click.option("--split-file", default=None, expose_value=False, callback=_set_ovr("split_file"))
@_split_opt
@_allow_test_opt
def vision_ablate(corpus, benchmark, hard, backends, out, ovr_split, allow_test):
    """Tesseract vs VLM: value extraction, label->value binding, latency, tokens (no LLM answering needed)."""
    from documind.evaluation.benchmark import load_benchmark
    from documind.evaluation.vision_eval import vision_ablation, vision_markdown
    from documind.ingest.parsers import parse_corpus
    from documind.ingest.vision import CachedVision
    from documind.llm import OllamaClient, OllamaError

    s = get_settings()
    out.mkdir(parents=True, exist_ok=True)
    qs = _queries(benchmark, ovr_split, hard if hard.exists() else None)
    if ovr_split == "test":
        _spend_test("eval vision-ablate", out, len(qs), False, allow_test)
    docs = parse_corpus(corpus)
    paths = {Path(b.image_path).name: b.image_path for d in docs for b in d.blocks if b.type == "image"}
    online = True
    try:
        OllamaClient(s.ollama_host).list_models()
    except OllamaError:
        online = False
    chosen = {}
    for kind in [x.strip() for x in backends.split(",") if x.strip()]:
        if kind != "tesseract" and not online:
            click.echo(f"  [skip] {kind}: Ollama not reachable at {s.ollama_host}")
            continue
        b = _vision_backend(kind, s)
        chosen[kind] = CachedVision(b, out / f"cache_{kind}.json") if kind != "routed" else b
    R = vision_ablation(qs, paths, chosen, log=click.echo)
    (out / "vision.json").write_text(json.dumps(R, indent=1), encoding="utf-8")
    (out / "ablation_vision.md").write_text(vision_markdown(R), encoding="utf-8")
    click.echo((out / "ablation_vision.md").read_text(encoding="utf-8"))


@eval_group.command("fusion-matrix")
@_common
@click.option("--hard", type=click.Path(path_type=Path), default=Path("data/synth/paraphrase_hard.jsonl"), show_default=True)
@_split_opt
@_allow_test_opt
def fusion_matrix_cmd(corpus, benchmark, out, text_kind, clip_kind, vision_kind, strategy, k, no_alt, hard, ovr_split, allow_test):
    """Group x channel matrix (lexical / paraphrase_hard / visual_only / conflict) with paired tests."""
    from documind.evaluation.ablations import fusion_matrix
    from documind.evaluation.benchmark import load_benchmark
    from documind.ingest.pipeline import build_index

    out.mkdir(parents=True, exist_ok=True)
    docs, vis, te, ce, vb, s = _prepare(corpus, out, text_kind, clip_kind, vision_kind)
    ix = build_index(docs, strategy, te, ce, vis, use_alt=not no_alt)
    qs = _queries(benchmark, ovr_split, hard if hard.exists() else None)
    if ovr_split == "test":
        _spend_test("eval fusion-matrix", out, len(qs), False, allow_test)
    res = fusion_matrix(ix, te, ce, qs, k=k, log=click.echo)
    (out / "fusion_matrix.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    meta = _meta(te, ce, vb, strategy, k)
    meta["no_alt"] = no_alt
    (out / "run_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    from documind.evaluation.report import fusion_markdown

    (out / "ablation_fusion.md").write_text(fusion_markdown(res, meta), encoding="utf-8")
    click.echo(f"Wrote {out / 'ablation_fusion.md'}")


@eval_group.command("calibrate-gate")
@_common
@click.option("--cost-hallucination", default=3.0, show_default=True, help="cost of answering an unanswerable query, relative to abstention")
@click.option("--cost-abstention", default=1.0, show_default=True)
def calibrate(corpus, benchmark, out, text_kind, clip_kind, vision_kind, strategy, k, no_alt, cost_hallucination, cost_abstention):
    """Fit the abstention gate on the DEV split and pick its threshold by expected cost; writes gate.json + gate_curve.json."""
    from documind.evaluation.ablations import calibrate_gate_dev
    from documind.ingest.pipeline import build_index
    from documind.pipeline import DocuMind
    from documind.retrieval.retriever import Retriever

    out.mkdir(parents=True, exist_ok=True)
    docs, vis, te, ce, vb, s = _prepare(corpus, out, text_kind, clip_kind, vision_kind)
    ix = build_index(docs, strategy, te, ce, vis, use_alt=not no_alt)
    dev = _queries(benchmark, "dev")
    gate, rep = calibrate_gate_dev(DocuMind(ix, Retriever(ix, te, ce)), dev, k, cost_hallucination, cost_abstention)
    gate.save(out / "gate.json")
    (out / "gate_curve.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    op = rep["operating_point"]
    click.echo(f"dev operating point (hallucination {cost_hallucination:g}x abstention): threshold {op['threshold']:.3f}; abstains on {op['unans_abstained']}/{op['n_unanswerable']} unanswerable, wrongly refuses {op['ans_abstained']}/{op['n_answerable']} answerable")


@eval_group.command("tune-fusion")
@click.option("--out", type=click.Path(path_type=Path), default=Path("reports/fusion_tuned.json"), show_default=True)
@click.option("--runs", type=click.Path(path_type=Path), default=Path("reports"), show_default=True, help="where fusion_pixel_dev/ (the H2b evidence) lives")
@click.option("--folds", default=5, show_default=True)
@_common_noout
def tune_fusion(corpus, benchmark, out, text_kind, clip_kind, vision_kind, strategy, k, no_alt, runs, folds):
    """Nested-CV fusion tuning on DEV only, on the DEPLOYMENT index (use the same --vision/--clip flags as the final run, no --no-alt).
    The router is selected iff H2b PASSED on dev AND it beats the tuned global config in nested CV (pre-registered rule)."""
    from documind.evaluation.benchmark import EvidenceResolver
    from documind.evaluation.prereg import evaluate
    from documind.evaluation.tuning import build_pools, tune
    from documind.ingest.pipeline import build_index
    from documind.retrieval.retriever import ALL_CHANNELS, Retriever

    from documind.evaluation.prereg import ROUTER_MARGIN_PTS, VISUAL_LEXICON
    from documind.evaluation.router_audit import classifier_audit, router_floor, router_scope
    from documind.evaluation.tuning import router_adoption, router_vs_global

    if not (runs / "router_classifier_audit.json").exists():
        raise SystemExit(f"the router classifier audit is missing: run `eval router-audit --with-hard --out {runs}/router_classifier_audit.json` first. "
                         "The router's recall floor is part of the adoption rule and must be known before tuning.")
    h2b = evaluate(runs).get("H2b")
    if h2b is None:
        raise SystemExit(f"H2b has not been evaluated: run `eval fusion-matrix --split dev --no-alt --vision none --out {runs}/fusion_pixel_dev` first. "
                         "The router decision must come from that dev result BEFORE tuning and before the test run.")
    out.parent.mkdir(parents=True, exist_ok=True)
    work = out.parent / "tune_work"
    docs, vis, te, ce, vb, s = _prepare(corpus, work, text_kind, clip_kind, vision_kind)
    ix = build_index(docs, strategy, te, ce, vis, use_alt=not no_alt)
    dev = _queries(benchmark, "dev")
    channels = [c for c in ALL_CHANNELS if c != "clip" or (ix.has_clip and ce is not None)]
    pools = build_pools(Retriever(ix, te, ce), dev, EvidenceResolver(ix.docs), channels)
    res = tune(pools, channels, k, folds)
    audit = classifier_audit(dev, VISUAL_LEXICON)
    floor = router_floor(audit)
    res["router_vs_global"] = router_vs_global(res, pools, ROUTER_MARGIN_PTS)
    adoption = router_adoption(res, h2b["status"], floor, ROUTER_MARGIN_PTS)
    res["router_adoption"], res["router_scope"] = adoption, router_scope(audit)
    res["selected"] = "router" if adoption["adopted"] else "global"
    res["selection_reason"] = ("router adopted: " if adoption["adopted"] else "global kept: ") + "; ".join(adoption["reasons"])
    res["h2b"] = {"status": h2b["status"], "diff": h2b["diff"], "lo": h2b["lo"], "hi": h2b["hi"], "n": h2b["n"]}
    res["split"] = "dev"
    for name in ("global", "router"):
        if name in res:
            res[name]["nested"].pop("hits", None)  # per-query vectors were only needed for the paired comparison
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    for name in ("global", "router"):
        if name in res:
            n = res[name]["nested"]
            click.echo(f"{name}: nested dev hit@{k} {100 * n['tuned_hit']['mean']:.0f}% vs untuned {100 * n['default_hit']:.0f}% ({n['gain_vs_default_pts']:+.1f} pts, p={n['p_vs_default']:.3f}); stable selection: {n['selection_stable']}")
    rg = res["router_vs_global"]
    if rg:
        click.echo(f"router vs tuned global (paired, nested): {rg['diff_pts']:+.1f} pts [{rg['lo']:+.0f}, {rg['hi']:+.0f}], p={rg['p']:.3f} (margin {rg['margin_pts']:.1f}; MDE at the routed share ~{rg['mde_pts_at_routed_share']} pts)")
    click.echo(f"selected: {res['selected']} ({res['selection_reason']})")


@eval_group.command("qto-cv")
@click.option("--out", type=click.Path(path_type=Path), default=Path("reports/qto_cv.json"), show_default=True)
@_common_noout
def qto_cv_cmd(corpus, benchmark, out, text_kind, clip_kind, vision_kind, strategy, k, no_alt):
    """Query-type-out CV on DEV: tune fusion on all-but-one query type, test on the held-out type. Is the fusion gain type-specific?"""
    from documind.evaluation.benchmark import EvidenceResolver
    from documind.evaluation.tuning import build_pools, qto_cv
    from documind.ingest.pipeline import build_index
    from documind.retrieval.retriever import ALL_CHANNELS, Retriever

    out.parent.mkdir(parents=True, exist_ok=True)
    docs, vis, te, ce, vb, s = _prepare(corpus, out.parent / "qto_work", text_kind, clip_kind, vision_kind)
    ix = build_index(docs, strategy, te, ce, vis, use_alt=not no_alt)
    channels = [c for c in ALL_CHANNELS if c != "clip" or (ix.has_clip and ce is not None)]
    pools = build_pools(Retriever(ix, te, ce), _queries(benchmark, "dev"), EvidenceResolver(ix.docs), channels)
    res = qto_cv(pools, channels, k)
    res["stub_models"] = bool(getattr(te, "is_stub", False) or getattr(ce, "is_stub", False))
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    click.echo(f"{'held-out type':22s} {'n':>3s} {'tuned':>6s} {'best-single':>11s} {'default':>8s}")
    for t, r in res["types"].items():
        click.echo(f"{t:22s} {r['n']:3d} {100 * r['tuned']:5.0f}% {100 * r['best_single']:10.0f}% {100 * r['default']:7.0f}%")
    a = res["tuned_vs_best_single"]
    click.echo(f"\ntuned vs best-single on unseen types: {a['diff_pts']:+.1f} pts [{a['lo']:+.0f}, {a['hi']:+.0f}], p={a['p']:.3f}; tuned beats best-single on {res['types_where_tuned_beats_best_single']}/{len(res['types'])} types; "
               f"{res['distinct_configs_chosen']} distinct configs chosen -> {'TYPE-SPECIFIC' if res['type_specific'] else 'type-invariant'}")
    if res["stub_models"]:
        click.echo("WARNING: stand-in models; plumbing only, not a result.")


@eval_group.command("overlap-regress")
@click.option("--matrix", type=click.Path(exists=True, path_type=Path), default=Path("reports/fusion_dev/fusion_matrix.json"), show_default=True, help="fusion_matrix.json from `eval fusion-matrix --split dev`")
@click.option("--benchmark", type=click.Path(exists=True, path_type=Path), default=Path("data/synth/benchmark.jsonl"), show_default=True)
@click.option("--out", type=click.Path(path_type=Path), default=Path("reports/overlap_regression.json"), show_default=True)
@click.option("--split-file", default=None, expose_value=False, callback=_set_ovr("split_file"))
@click.option("--with-hard", is_flag=True, expose_value=False, callback=_flag_ovr("with_hard"))
def overlap_regress(matrix, benchmark, out, split_file=None):
    """Does fusion help beyond lexical overlap? Logistic regression of hit on overlap x channel, cluster-robust by query."""
    from documind.evaluation.overlap_regression import interpret, regress

    M = json.loads(matrix.read_text(encoding="utf-8"))
    qs = _queries(benchmark, "dev")
    chans = [c for c in ("bm25", "dense", "fused") if c in M["per_query"]]
    R = regress(qs, M["per_query"], tuple(chans))
    R["interpretation"] = interpret(R)
    out.write_text(json.dumps(R, indent=1), encoding="utf-8")
    click.echo(f"{R['n_queries']} text-evidence dev queries; hit rate by channel: " + ", ".join(f"{c} {100 * v:.0f}%" for c, v in R["hit_rate_by_channel"].items()))
    for n, c in R["coefficients"].items():
        if n in ("overlap", "channel_dense", "channel_fused", "dense:overlap", "fused:overlap"):
            click.echo(f"  {n:16s} {c['coef']:+7.2f}  (se {c['se']:.2f}, p={c['p']:.3f})")
    click.echo(R["interpretation"])


@eval_group.command("router-audit")
@click.option("--benchmark", type=click.Path(exists=True, path_type=Path), default=Path("data/synth/benchmark.jsonl"), show_default=True)
@click.option("--out", type=click.Path(path_type=Path), default=Path("reports/router_classifier_audit.json"), show_default=True)
@click.option("--split-file", default=None, expose_value=False, callback=_set_ovr("split_file"))
@click.option("--with-hard", is_flag=True, expose_value=False, callback=_flag_ovr("with_hard"))
@_split_opt
def router_audit_cmd(benchmark, out, ovr_split):
    """Router classifier vs ground truth (the gold evidence includes an image). No models needed; bounds the router's possible gain."""
    from documind.evaluation.prereg import VISUAL_LEXICON
    from documind.evaluation.router_audit import classifier_audit

    qs = _queries(benchmark, ovr_split if ovr_split != "all" else "dev")
    from documind.evaluation.router_audit import router_floor, router_scope

    a = classifier_audit(qs, VISUAL_LEXICON)
    a["floor"], a["scope"] = router_floor(a), router_scope(a)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(a, indent=1), encoding="utf-8")
    click.echo(f"n={a['n']}  precision {a['precision']:.2f}  recall {a['recall']:.2f}  F1 {a['f1']:.2f}")
    f = a["floor"]
    click.echo(f"recall floor on '{f['group']}': {f['recall']} (n={f['n']}, floor {f.get('floor')}) -> {'MET: H2b is testable' if f['ok'] else 'NOT MET: H2b would be UNTESTABLE (' + f['reason'] + ')'}")
    click.echo("scope (groups where the router fires): " + ", ".join(f"{g} {'IN' if v['in_scope'] else 'OUT'} ({v['recall']:.2f}, n={v['n']})" for g, v in a["scope"].items()))
    for t, c in a["by_type"].items():
        if c["image_queries"]:
            click.echo(f"  {t:20s} image-evidence queries {c['image_queries']:3d}  routed visual {c['tp']:3d}  (recall {c['recall']:.2f})")


@eval_group.command("citation-structure")
@_common
@click.option("--strategies", default="fixed,semantic,layout", show_default=True)
@click.option("--channels", default="bm25", show_default=True, help="bm25 only = a REAL result even with stand-in embedders; add dense,clip for the full retriever")
@_split_opt
def citation_structure_cmd(corpus, benchmark, out, text_kind, clip_kind, vision_kind, strategy, k, no_alt, strategies, channels, ovr_split):
    """Structural ceiling of citation correctness per chunking strategy (no LLM): does the top-ranked chunk even contain the gold evidence?"""
    from documind.evaluation.citation_structure import ORDER, structural_ceiling
    from documind.ingest.pipeline import build_index
    from documind.retrieval.retriever import Retriever, RetrieverConfig

    out.mkdir(parents=True, exist_ok=True)
    docs, vis, te, ce, vb, s = _prepare(corpus, out, text_kind, clip_kind, vision_kind)
    qs = _queries(benchmark, ovr_split if ovr_split != "all" else "dev")
    cfg = RetrieverConfig(channels=tuple(c.strip() for c in channels.split(",")))
    res = {}
    click.echo(f"{'strategy':10s} " + " ".join(f"{c:>22s}" for c in ORDER) + f" {'top-k complete':>15s}")
    for strat in [x.strip() for x in strategies.split(",")]:
        ix = build_index(docs, strat, te, ce, vis, use_alt=not no_alt)
        r = Retriever(ix, te, ce, cfg)
        res[strat] = structural_ceiling(ix, qs, lambda q, r=r: [h.chunk for h in r.retrieve(q, depth=max(30, k)).hits], k)
        click.echo(f"{strat:10s} " + " ".join(f"{100 * res[strat]['top1'][c]:21.1f}%" for c in ORDER) + f" {100 * res[strat]['topk_complete']:14.1f}%")
    meta = _meta(te, ce, vb, strategy, k)
    meta.update(channels=channels, split=ovr_split)
    (out / "citation_structure.json").write_text(json.dumps({"meta": meta, "strategies": res}, indent=1), encoding="utf-8")
    if meta["stub_models"] and channels != "bm25":
        click.echo("WARNING: stand-in dense/CLIP channels in use; only bm25-only results are real.")


@eval_group.command("chunking-answer-ablation")
@_common
@click.option("--llm", type=click.Choice(["ollama", "extractive"]), default="extractive", show_default=True)
@click.option("--strategies", default="fixed,semantic,layout", show_default=True)
@click.option("--gate-default", is_flag=True, help="keep the abstention gate (default: a permissive gate so abstention does not confound the comparison)")
@_split_opt
def chunking_answer_ablation_cmd(corpus, benchmark, out, text_kind, clip_kind, vision_kind, strategy, k, no_alt, llm, strategies, gate_default, ovr_split):
    """Does chunking change ANSWER quality, beyond retrieval recall? Dev split only. 'extractive' is a plumbing check, not a result."""
    from documind.evaluation.ablations import chunking_answer_ablation
    from documind.guardrail import EvidenceGate
    from documind.llm import OllamaClient
    from documind.pipeline import DocuMind

    if ovr_split == "test":
        raise SystemExit("chunking-answer-ablation is a dev-split analysis")
    out.mkdir(parents=True, exist_ok=True)
    docs, vis, te, ce, vb, s = _prepare(corpus, out, text_kind, clip_kind, vision_kind)
    qs = _queries(benchmark, "dev")
    factory = lambda ix, r: DocuMind(ix, r, llm=OllamaClient(s.ollama_host) if llm == "ollama" else None, llm_model=s.llm_model, gate=(EvidenceGate() if gate_default else EvidenceGate.permissive()),
                                     use_extractive=(llm == "extractive"), num_ctx=s.num_ctx)
    res = chunking_answer_ablation(docs, vis, qs, te, ce, factory, tuple(x.strip() for x in strategies.split(",")), k, None, click.echo)
    res["meta"] = _meta(te, ce, vb, strategy, k, {"ollama": s.llm_model, "extractive": "extractive-baseline"}[llm])
    (out / "chunking_answer.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    click.echo("paired (exact McNemar, Holm-adjusted):")
    for r in res["paired"]:
        click.echo(f"  {r['a']} vs {r['b']} [{r['metric']}] {r['diff_pts']:+.1f} pts  only-a {r['only_a']} / only-b {r['only_b']}  p={r['p']:.3f}  p_holm={r['p_holm']:.3f}")
    if llm == "extractive":
        click.echo("NOTE: extractive baseline answerer; plumbing only, not a result.")


@eval_group.command("gate-utility")
@click.option("--curve", type=click.Path(exists=True, path_type=Path), default=Path("reports/dev_real/gate_curve.json"), show_default=True)
@click.option("--out", type=click.Path(path_type=Path), default=Path("reports/gate_utility.json"), show_default=True)
def gate_utility_cmd(curve, out):
    """Sensitivity of the guardrail operating point to the hallucination:abstention cost ratio (dev): break-even ratios and the stable interval."""
    from documind.evaluation.ablations import gate_utility

    c = json.loads(curve.read_text(encoding="utf-8"))
    r = gate_utility(c["probs"], c["answerable"])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(r, indent=1), encoding="utf-8")
    click.echo(f"dev: {r['n_unanswerable']} unanswerable / {r['n_answerable']} answerable. reference ratio {r['reference_ratio']:g} -> threshold {r['reference_threshold']:.3f}")
    click.echo(f"{'ratio':>6s} {'threshold':>9s} {'abstain unans':>13s} {'false abstain':>13s}")
    for t in r["table"]:
        click.echo(f"{t['ratio']:6g} {t['threshold']:9.3f} {100 * t['abstain_unanswerable']:12.0f}% {100 * t['false_abstain']:12.0f}%")
    lo, hi = r["stable_interval"]
    click.echo(f"recommended point is unchanged for ratios in [{lo}, {hi}] (grid 0.25); it changes at ratios: {', '.join(str(x) for x in r['break_even_ratios'][:8]) or 'none up to 20'}")


@eval_group.command("router-confusion")
@click.option("--corpus", type=click.Path(exists=True, path_type=Path), default=Path("data/synth/corpus"), show_default=True)
@click.option("--benchmark", type=click.Path(exists=True, path_type=Path), default=Path("data/synth/benchmark.jsonl"), show_default=True)
@click.option("--out", type=click.Path(path_type=Path), default=Path("reports/router_confusion.json"), show_default=True)
@click.option("--split-file", default=None, expose_value=False, callback=_set_ovr("split_file"))
@click.option("--with-hard", is_flag=True, expose_value=False, callback=_flag_ovr("with_hard"))
@_split_opt
def router_confusion(corpus, benchmark, out, ovr_split):
    """Per-keyword x query-type firing matrix, a diagnosis of every image type the router misses, and a test of candidate lexicon repairs."""
    from documind.evaluation.prereg import VISUAL_LEXICON
    from documind.evaluation.router_audit import PLAN_AUGMENTATION, caption_lexicon, compare_lexicons, keyword_confusion
    from documind.ingest.parsers import parse_corpus

    qs = _queries(benchmark, ovr_split if ovr_split != "all" else "dev")
    kc = keyword_confusion(qs, VISUAL_LEXICON)
    docs = parse_corpus(corpus)
    cands = {"original": VISUAL_LEXICON, "plan_augmentation": VISUAL_LEXICON + PLAN_AUGMENTATION, "caption_derived (diagnostic)": sorted(set(VISUAL_LEXICON) | set(caption_lexicon(docs)))}
    cmp_ = compare_lexicons(qs, cands)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"confusion": kc, "candidates": cmp_}, indent=1), encoding="utf-8")
    click.echo("image-evidence types: recall and diagnosis")
    for t, d in kc["image_types"].items():
        click.echo(f"  {t:18s} n={d['n']:3d} routed {d['routed']:3d}  recall {d['recall']:.2f}  {d['diagnosis']}")
    fired = {w: c for w, c in kc["words"].items() if c["by_type"]}
    click.echo(f"words that fire at all: {', '.join(sorted(fired))}")
    click.echo(f"words that NEVER fire on any query: {', '.join(kc['never_fire'])}")
    click.echo(f"words that fire on TEXT queries (false positives): {', '.join(kc['false_positive_words']) or 'none'}")
    click.echo("candidate lexicons (recall by type):")
    for n, c in cmp_.items():
        click.echo(f"  {n:30s} size {c['size']:3d} P {c['precision']:.2f} R {c['recall']:.2f} F1 {c['f1']:.2f}  " + ", ".join(f"{t} {r:.2f}" for t, r in c["recall_by_type"].items()))


@eval_group.command("lexicon-ablate")
@click.option("--corpus", type=click.Path(exists=True, path_type=Path), default=Path("data/synth/corpus"), show_default=True)
@click.option("--benchmark", type=click.Path(exists=True, path_type=Path), default=Path("data/synth/benchmark.jsonl"), show_default=True)
@click.option("--matrix", type=click.Path(path_type=Path), default=Path("reports/fusion_pixel_dev/fusion_matrix.json"), show_default=True, help="pixel-only fusion matrix: adds the simulated gain to the ranges")
@click.option("--expand-model", default=None, help="a DIFFERENT local model that proposes extra keywords (it sees the keywords only, never queries)")
@click.option("--n-random", default=300, show_default=True)
@click.option("--out", type=click.Path(path_type=Path), default=Path("reports/router_audit.json"), show_default=True)
@click.option("--split-file", default=None, expose_value=False, callback=_set_ovr("split_file"))
@click.option("--with-hard", is_flag=True, expose_value=False, callback=_flag_ovr("with_hard"))
@_split_opt
def lexicon_ablate(corpus, benchmark, matrix, expand_model, n_random, out, ovr_split):
    """Perturb the router lexicon (A leave-one-out, B random same-size, C model expansion) and report the range of F1 (and simulated gain)."""
    from documind.evaluation.prereg import VISUAL_LEXICON
    from documind.evaluation.router_audit import corpus_vocab, expand_lexicon, lexicon_ablation
    from documind.ingest.parsers import parse_corpus
    from documind.llm import OllamaClient, OllamaError

    qs = _queries(benchmark, ovr_split if ovr_split != "all" else "dev")
    vocab = corpus_vocab([d.text for d in parse_corpus(corpus)], set(VISUAL_LEXICON))
    pq = json.loads(matrix.read_text(encoding="utf-8"))["per_query"] if matrix.exists() else None
    exp = None
    if expand_model:
        s = get_settings()
        try:
            exp = expand_lexicon(OllamaClient(s.ollama_host), expand_model, VISUAL_LEXICON)
            click.echo(f"C: {expand_model} proposed {len(exp)} extra keywords")
        except OllamaError as e:
            click.echo(f"C skipped: {e}")
    res = lexicon_ablation(qs, VISUAL_LEXICON, vocab, pq, n_random, 0, exp)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    b, A, B = res["baseline"], res["A_leave_one_out"], res["B_random_replacement"]
    click.echo(f"baseline F1 {b['f1']:.2f} (P {b['precision']:.2f}, R {b['recall']:.2f}); A leave-one-out F1 [{A['f1_min']:.2f}, {A['f1_max']:.2f}]; B random lexicons F1 mean {B['f1_mean']:.2f} (5-95%: {B['f1_p05']:.2f}-{B['f1_p95']:.2f})")
    if "gain_min" in res["range"]:
        click.echo(f"simulated router gain over plain RRF across perturbations: {res['range']['gain_min']:+.1f} to {res['range']['gain_max']:+.1f} pts")
    else:
        click.echo("(no pixel-only fusion matrix found: gain range not computed)")


@eval_group.command("judge-sheet")
@click.option("--run", "run_dir", type=click.Path(exists=True, path_type=Path), default=Path("reports/test_real"), show_default=True)
@click.option("--n", default=60, show_default=True)
@click.option("--seed", default=0, show_default=True)
@click.option("--force", is_flag=True, help="overwrite an existing sheet (refused if any row has already been graded)")
@click.option("--dry-run", is_flag=True, help="print the per-type allocation only; write nothing (preview it on a dev run BEFORE the test pass)")
@click.pass_context
def judge_sheet(ctx, run_dir, n, seed, force, dry_run):
    """Export the blind, stratified judge sheet (no model names, no scores, no channels, opaque row ids, seeded shuffle) for you to grade. Locked once exported."""
    ctx.invoke(judge_sample, run_dir=run_dir, n=n, seed=seed, force=force, dry_run=dry_run)


@eval_group.command("judge-sample")
@click.option("--run", "run_dir", type=click.Path(exists=True, path_type=Path), default=Path("reports/run1"), show_default=True)
@click.option("--n", default=60, show_default=True)
@click.option("--seed", default=0, show_default=True)
@click.option("--force", is_flag=True)
@click.option("--dry-run", is_flag=True)
def judge_sample(run_dir, n, seed, force, dry_run):
    """Step 1: write a BLIND, type-stratified sheet for you to grade (no judge/rule labels shown), plus a key and a manifest that lock it."""
    from documind.evaluation.benchmark import load_benchmark
    from documind.evaluation.judge import read_sheet, sample_for_human, sheet_manifest, write_sheet

    recs = [json.loads(x) for x in (run_dir / "traces.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    qs = []
    for f in ("data/synth/benchmark.jsonl", "data/synth/paraphrase_hard.jsonl"):
        if Path(f).exists():
            qs += load_benchmark(Path(f))
    blind, key = sample_for_human(recs, qs, n, seed)
    if not blind:
        raise SystemExit("no answered responses in these traces (was the run made with --llm?): nothing to grade")
    man = sheet_manifest(blind, key, recs, qs, n, seed)
    click.echo(f"{man['method']}\n  {'type':22s} answered  on sheet")
    for ty in sorted(set(man["pool_answered_by_type"]) | set(man["chosen_by_type"])):
        click.echo(f"  {ty:22s} {man['pool_answered_by_type'].get(ty, 0):8d}  {man['chosen_by_type'].get(ty, 0):8d}")
    if man["answerable_types_with_zero_graded_rows"]:
        click.echo("WARNING: answerable types with ZERO graded rows (every response abstained, or the run has none): " + ", ".join(man["answerable_types_with_zero_graded_rows"]))
    click.echo(f"per-type n: min {man['min_per_type']}, max {man['max_per_type']}. Pooled kappa is over this stratified design; per-type kappa is underpowered and will not be reported.")
    if dry_run:
        return
    sheet_path = run_dir / "judge" / "human_sheet.csv"
    if sheet_path.exists():
        graded = sum(1 for r in read_sheet(sheet_path) if (r.get("human_answer") or "").strip() or (r.get("human_citations") or "").strip())
        if graded:
            raise SystemExit(f"REFUSING: {sheet_path} already has {graded} graded row(s). The sheet is locked; overwriting it would destroy your grades.")
        if not force:
            raise SystemExit(f"REFUSING: {sheet_path} was already exported (the sheet is locked once exported). Use --force only if you have graded nothing.")
    write_sheet(blind, sheet_path)
    (run_dir / "judge" / "sample_key.json").write_text(json.dumps(key), encoding="utf-8")
    (run_dir / "judge" / "sheet_manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    click.echo(f"Wrote {len(blind)} rows to {sheet_path} (columns: {', '.join(man['columns_shown_to_grader'])}). Fill human_answer (correct|partial|wrong) and human_citations (supported|unsupported|none), "
               "do NOT add, delete, edit or re-order rows (judge-kappa verifies the sheet's hash), then run judge-run and judge-kappa.")


@eval_group.command("judge-run")
@click.option("--run", "run_dir", type=click.Path(exists=True, path_type=Path), default=Path("reports/run1"), show_default=True)
@click.option("--which", type=click.Choice(["sample", "all"]), default="sample", show_default=True)
@click.option("--model", default=None, help="judge model (default: OLLAMA_LLM_MODEL). Prefer one different from the answering model.")
@click.option("--exploratory", is_flag=True, help="run even though the judge prompt/decoding differs from the sealed one (the result is then labelled EXPLORATORY by report build)")
def judge_run(run_dir, which, model, exploratory):
    """Step 2: run the LLM judge on the same sample (or on every answered trace)."""
    from documind.evaluation.benchmark import load_benchmark
    from documind.evaluation.judge import Judge
    from documind.evaluation.prompt_seal import JUDGE_KEYS, current_prompt_hashes, mismatches, sealed_hashes
    from documind.llm import OllamaClient

    sealed = sealed_hashes()
    if sealed is not None and (mm := mismatches(sealed, keys=JUDGE_KEYS)) and not exploratory:
        raise SystemExit("REFUSING: the judge differs from the sealed one, so its kappa would not be the pre-registered measurement:\n  - " + "\n  - ".join(mm)
                         + "\nRestore the rubric/parser/decoding (or pass --exploratory).")
    s = get_settings()
    qs = {}
    for f in ("data/synth/benchmark.jsonl", "data/synth/paraphrase_hard.jsonl"):
        if Path(f).exists():
            qs.update({q.qid: q for q in load_benchmark(Path(f))})
    recs = {r["qid"]: r for r in (json.loads(x) for x in (run_dir / "traces.jsonl").read_text(encoding="utf-8").splitlines() if x.strip())}
    ids = [k["qid"] for k in json.loads((run_dir / "judge" / "sample_key.json").read_text(encoding="utf-8"))] if which == "sample" else [i for i, r in recs.items() if r["stage"] == "full" and not r["abstained"]]
    j = Judge(OllamaClient(s.ollama_host), model or s.llm_model, s.num_ctx)
    out = {}
    for n, i in enumerate(ids, 1):
        r = recs[i]
        out[i] = j.grade(r["question"], qs[i].answer, r["answer"], r.get("cited_texts", {}))
        if n % 10 == 0:
            click.echo(f"  judged {n}/{len(ids)}")
    name = "judge_sample.json" if which == "sample" else "judge_all.json"
    (run_dir / "judge").mkdir(exist_ok=True)
    allh = current_prompt_hashes()
    (run_dir / "judge" / name).write_text(json.dumps({"model": j.model, "labels": out, "prompt_hashes": {k: allh[k] for k in JUDGE_KEYS}}, indent=1), encoding="utf-8")
    click.echo(f"Wrote {run_dir / 'judge' / name}")


@eval_group.command("judge-kappa")
@click.option("--run", "run_dir", type=click.Path(exists=True, path_type=Path), default=Path("reports/run1"), show_default=True)
@click.option("--bar", default=0.6, show_default=True)
def judge_kappa(run_dir, bar):
    """Step 3: Cohen's kappa of judge and rule-based grader vs YOUR labels (refuses if the sheet was edited after export)."""
    from documind.evaluation.judge import calibrate, calibration_markdown, read_sheet, sheet_digest

    jd = run_dir / "judge"
    sheet = read_sheet(jd / "human_sheet.csv")
    key = {k["row_id"]: k for k in json.loads((jd / "sample_key.json").read_text(encoding="utf-8"))}
    man = json.loads((jd / "sheet_manifest.json").read_text(encoding="utf-8"))
    if sheet_digest(sheet) != man["sheet_sha256"]:
        raise SystemExit("REFUSING: the sheet's questions/answers/rows differ from what was exported (a row was added, removed, edited or re-ordered). Restore the exported sheet and enter grades in the two human_* columns only.")
    human = [{**r, "qid": key[r["row_id"]]["qid"]} for r in sheet]
    J = json.loads((jd / "judge_sample.json").read_text(encoding="utf-8"))
    recs = {r["qid"]: r for r in (json.loads(x) for x in (run_dir / "traces.jsonl").read_text(encoding="utf-8").splitlines() if x.strip())}
    rule = {i: recs[i]["rule"] for i in J["labels"] if "rule" in recs[i]}
    try:
        C = calibrate(human, J["labels"], rule, {k["qid"]: k["type"] for k in key.values()})
    except ValueError as e:
        raise SystemExit(f"REFUSING: {e}")
    (run_dir / "judge_calibration.md").write_text(calibration_markdown(C, J["model"], bar), encoding="utf-8")
    slim = {k: v for k, v in C.items() if not k.endswith("_disagreements")}
    (run_dir.parent / "kappa.json").write_text(json.dumps({**slim, "judge_model": J["model"], "prompt_hashes": J.get("prompt_hashes"),
                                                           "sheet": {k: man[k] for k in ("method", "n", "seed", "min_per_type", "max_per_type", "chosen_by_type")}}, indent=1), encoding="utf-8")
    click.echo((run_dir / "judge_calibration.md").read_text(encoding="utf-8").split("## Rule-based")[0])


@eval_group.command("delta")
@click.option("--a", "a_dir", type=click.Path(exists=True, path_type=Path), required=True, help="baseline run dir, e.g. the stand-in run")
@click.option("--b", "b_dir", type=click.Path(exists=True, path_type=Path), required=True, help="comparison run dir, e.g. the real-model run")
@click.option("--a-name", default="stand-in", show_default=True)
@click.option("--b-name", default="real", show_default=True)
@click.option("--out", type=click.Path(path_type=Path), default=None)
def delta(a_dir, b_dir, a_name, b_name, out):
    """Delta table between two runs (stand-in vs real models)."""
    from documind.evaluation.report import build_delta, build_paired_delta

    try:
        md = build_paired_delta(a_dir, b_dir, a_name, b_name)  # paired on the same queries, with the pre-registered overestimate flag
    except FileNotFoundError as e:
        click.echo(f"note: {e}; falling back to the unpaired interval comparison")
        md = build_delta(a_dir, b_dir, a_name, b_name)
    (out or b_dir / f"delta_vs_{a_name}.md").write_text(md, encoding="utf-8")
    click.echo(md)


@eval_group.command("report")
@click.option("--out", type=click.Path(exists=True, path_type=Path), default=Path("reports/run1"))
def report(out):
    """(Re)build report.md and dashboard.html from a run directory."""
    from documind.evaluation.report import build_report

    click.echo("\n".join(str(p) for p in build_report(out)))


if __name__ == "__main__":
    main()
