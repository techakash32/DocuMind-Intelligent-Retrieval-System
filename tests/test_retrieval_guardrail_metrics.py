import numpy as np
import pytest

from documind.embedding import HashEmbedder, StubClipEmbedder
from documind.evaluation.metrics import bootstrap_ci, needs_satisfied, score_answer, token_match
from documind.guardrail import EvidenceGate, parse_citations, unsupported_tokens
from documind.retrieval.bm25 import BM25
from documind.retrieval.fusion import minmax_fusion, rrf
from documind.text import tokenize


def test_tokenizer_keeps_ids_whole_and_split():
    t = tokenize("Fix ERR-4471 for 12.4 hours")
    assert "err-4471" in t and "err" in t and "4471" in t and "12.4" in t and "hour" in t and "for" not in t


def test_bm25_ranks_exact_id_first_and_oov_lowers_coverage():
    docs = [tokenize(x) for x in ["restart service for ERR-4471", "restart service for ERR-4472", "weather report"]]
    bm = BM25(docs)
    assert bm.top(tokenize("ERR-4471"), 3)[0][0] == 0
    full = bm.coverage(tokenize("restart service"), 0)
    with_oov = bm.coverage(tokenize("restart service eclipse z900"), 0)
    assert full > 0.9 and with_oov < 0.5  # unseen terms count as uncovered


def test_rrf_rewards_agreement_and_weights():
    fused = rrf({"a": [1, 2, 3], "b": [3, 1, 9]})
    assert fused[0][0] == 1
    w = rrf({"a": [1], "b": [2]}, weights={"b": 5.0})
    assert w[0][0] == 2


def test_minmax_fusion_orders():
    out = minmax_fusion({"a": [(1, 10.0), (2, 5.0)], "b": [(2, 0.9), (1, 0.1)]})
    assert {i for i, _ in out} == {1, 2}


def test_hash_embedder_normalised_and_deterministic():
    e = HashEmbedder()
    v = e.encode(["remote work policy", "remote work policy"])
    assert np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-5) and np.allclose(v[0], v[1])
    assert float(v[0] @ e.encode(["remote work policy days"])[0]) > float(v[0] @ e.encode(["battery weight"])[0])


def test_stub_clip_uses_sidecar(tmp_path):
    img = tmp_path / "a.png"
    img.write_bytes(b"x")
    (tmp_path / "a.png.desc.txt").write_text("bar chart of revenue", encoding="utf-8")
    c = StubClipEmbedder()
    sim = float(c.encode_images([str(img)])[0] @ c.encode_text(["bar chart revenue"])[0])
    assert sim > 0.5


def test_gate_fit_separates_and_roundtrips(tmp_path):
    rng = np.random.default_rng(0)
    X, y = [], []
    for _ in range(60):
        X.append({"coverage_top1": rng.uniform(0.6, 1), "coverage_max3": rng.uniform(0.6, 1), "dense_top1": rng.uniform(0.5, 0.9)}); y.append(1)
        X.append({"coverage_top1": rng.uniform(0, 0.3), "coverage_max3": rng.uniform(0, 0.3), "dense_top1": rng.uniform(0.0, 0.3)}); y.append(0)
    g = EvidenceGate.fit(X, y)
    assert not g.decide({"coverage_top1": 0.9, "coverage_max3": 0.9, "dense_top1": 0.8}).abstain
    assert g.decide({"coverage_top1": 0.1, "coverage_max3": 0.1, "dense_top1": 0.1}).abstain
    g.save(tmp_path / "g.json")
    g2 = EvidenceGate.load(tmp_path / "g.json")
    assert g2.threshold == g.threshold and g2.fitted


def test_uncalibrated_gate_default_is_coverage_rule():
    g = EvidenceGate()
    assert g.decide({"coverage_max3": 0.1}).abstain and not g.decide({"coverage_max3": 0.9}).abstain


def test_citation_parsing_and_unsupported_tokens():
    assert parse_citations("A [1] and B [2, 3].") == [1, 2, 3]
    ctx = "The limit is 3 days per week. Fix ERR-4471 by restarting api-proxy-7."
    assert unsupported_tokens("The limit is 3 days [1].", ctx) == []
    assert unsupported_tokens("The limit is 9 days [1].", ctx) == ["9"]
    assert "err-9999" in unsupported_tokens("See ERR-9999.", ctx)


@pytest.mark.parametrize("text,tok,ok", [
    ("battery is 14 hours", "14", True), ("battery is 114 hours", "14", False),
    ("weight 0.12 kg", "12", False), ("weight 1.25 kg", "1.2", False), ("weight 1.2 kg", "1.2", True),
    ("costs $1,299 total", "1299", True), ("region na leads", "na", True), ("analysis", "na", False),
])
def test_token_match_boundaries(text, tok, ok):
    from documind.text import norm_text

    assert token_match(norm_text(text), tok) is ok


def test_needs_pair_requires_proximity():
    assert needs_satisfied("NA 18.7\nEMEA 16.4", [["NA", "18.7"]])
    assert not needs_satisfied("18.7\n16.4\n" + "x" * 100 + "\nNA EMEA", [["NA", "18.7"]])  # values and labels detached


def test_score_answer_groups_ambiguous_and_citation_stripping():
    spec = {"kind": "groups", "groups": [["14"]]}
    assert score_answer("It lasts 14 hours [1]", spec)["correct"]
    assert not score_answer("It lasts 20 hours [14]", spec)["correct"]  # citation number must not count
    amb = {"kind": "ambiguous", "candidates": [{"name": "Aurora X200", "groups": [["14"]]}, {"name": "Cinder X200", "groups": [["22"]]}]}
    assert score_answer("Aurora X200: 14 h; Cinder X200: 22 h", amb)["correct"]
    assert score_answer("Do you mean the Aurora X200 or the Cinder X200?", amb)["correct"]
    assert not score_answer("It is 14 hours", amb)["correct"]


def test_bootstrap_ci_brackets_mean():
    m, lo, hi = bootstrap_ci([1, 0, 1, 1, 0, 1, 1, 1, 0, 1])
    assert lo <= m <= hi and 0 <= lo and hi <= 1


def test_strict_binding_distinguishes_aligned_from_detached_text():
    aligned = "NA 18.7\nEMEA 16.4\nAPAC 15.3"
    detached_short = "18.7\n16.4\n15.3\n5.3\nNA EMEA APAC LATAM"   # real Tesseract chart output; < 40 chars end to end
    assert needs_satisfied(aligned, [["NA", "18.7"]], strict=True)
    assert needs_satisfied(detached_short, [["NA", "18.7"]])                    # loose check is fooled
    assert not needs_satisfied(detached_short, [["NA", "18.7"]], strict=True)  # strict check is not
    assert needs_satisfied("Request timeout (s): 30", [["Request timeout", "30"]], strict=True)
    assert not needs_satisfied("Request timeout (s) is set in the legacy admin panel to 30", [["Request timeout", "30"]], strict=True)
    assert needs_satisfied("Region il us-east-1", [["Region", "us-east-1"]], strict=True)  # one OCR junk token tolerated


def test_model_lock_roundtrip_and_repo_mapping(tmp_path):
    from documind.models_lock import hf_repo, lock_models, revision_for

    lp = tmp_path / "models.lock.json"
    lock = lock_models(["all-MiniLM-L6-v2", "BAAI/bge-small-en-v1.5"], lp, resolver=lambda repo: "sha-" + repo.split("/")[-1])
    assert lock["sentence-transformers/all-MiniLM-L6-v2"] == "sha-all-MiniLM-L6-v2"
    assert revision_for("all-MiniLM-L6-v2", lp) == "sha-all-MiniLM-L6-v2" and revision_for("BAAI/bge-small-en-v1.5", lp) == "sha-bge-small-en-v1.5"
    assert revision_for("unlocked-model", lp) is None and hf_repo("x/y") == "x/y"


def test_retriever_uses_query_side_encoder_when_available():
    from documind.index import HybridIndex
    from documind.retrieval.retriever import Retriever
    from documind.schema import Chunk

    class E(HashEmbedder):
        def __init__(self): super().__init__(); self.q = 0
        def encode_query(self, texts, batch_size=64): self.q += 1; return self.encode(texts)

    e = E()
    c = Chunk("a::0", "a", "text", "hello world", "hello world", "fixed")
    ix = HybridIndex.build([c], {"a": "hello world"}, e)
    Retriever(ix, e).retrieve("hello")
    assert e.q == 1
