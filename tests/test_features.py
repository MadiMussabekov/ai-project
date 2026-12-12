"""Tests for the state features. Owner: Madi Mussabekov."""
from arr.features import bm25_confidence
from arr.retrieval import BM25Index

DOCS = [
    "json.dumps serialises an object to a JSON formatted string",
    "Use the pathlib module to work with file system paths",
    "The asyncio gather function runs awaitables concurrently",
    "Logging configuration with basicConfig and handlers",
]


def test_bm25_confidence_high_for_clear_winner():
    idx = BM25Index(DOCS)
    clear = bm25_confidence("json.dumps", idx)
    vague = bm25_confidence("zzzz qqqq", idx)
    assert clear["bm25_margin"] > 0.5  # one document stands out
    assert vague["bm25_log_top1"] == 0 and vague["bm25_margin"] == 0  # no match, no confidence
    assert 0 <= clear["bm25_peak"] <= 1
