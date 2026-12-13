"""Tests for retrieval backends. Owner: Altair Kabdrakhmanov."""
import numpy as np

from arr.retrieval import BM25Index, rrf, tokenize, top_k

DOCS = [
    "json.dumps serialises an object to a JSON formatted string",
    "Use the pathlib module to work with file system paths",
    "The asyncio gather function runs awaitables concurrently",
    "Logging configuration with basicConfig and handlers",
]


def test_tokenize_keeps_identifiers_and_parts():
    toks = tokenize("How does json.dumps handle skip_keys?")
    assert "json.dumps" in toks and "json" in toks and "dump" in toks
    assert "skip_keys" in toks and "skip" in toks
    assert "how" not in toks  # stop word removed


def test_bm25_ranks_exact_identifier_first():
    idx = BM25Index(DOCS)
    assert top_k(idx.scores("json.dumps"), 1)[0] == 0
    assert top_k(idx.scores("concurrent awaitables gather"), 1)[0] == 2


def test_bm25_unknown_terms_score_zero():
    idx = BM25Index(DOCS)
    assert np.all(idx.scores("zzzz qqqq") == 0)


def test_rrf_prefers_documents_ranked_high_by_both():
    fused = rrf([np.array([1, 2, 3]), np.array([2, 1, 4])])
    order = sorted(fused, key=fused.get, reverse=True)
    assert set(order[:2]) == {1, 2}
    assert fused[3] < fused[1] and fused[4] < fused[2]


def test_top_k_sorted_desc():
    s = np.array([0.1, 0.9, 0.5, 0.7])
    assert list(top_k(s, 3)) == [1, 3, 2]


def test_zfuse_alpha_extremes_follow_one_list():
    from arr.retrieval import Retriever
    rng = np.random.default_rng(0)
    sb, sd = rng.random(300), rng.random(300)
    r = Retriever.__new__(Retriever)  # zfuse needs no index
    order_b, _, _ = r.zfuse(sb, sd, 1.0)
    order_d, _, _ = r.zfuse(sb, sd, 0.0)
    assert order_b[0] == sb.argmax() and order_d[0] == sd.argmax()
    mixed, _, _ = r.zfuse(sb, sd, 0.5)
    assert len(set(mixed)) == len(mixed)  # no duplicates
