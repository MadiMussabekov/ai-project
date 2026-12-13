"""Tests for dataset loading and domain chunking. Owner: Azat Amen."""
import json

from arr import data
from arr.features import FeatureExtractor, question_type, surface_features
from arr.retrieval import BM25Index

PAGE = """Section one
===========

First paragraph about json.dumps with enough words to be kept as a passage in the corpus here.

Second paragraph describing skip_keys and other options of the encoder in a few more words.

Section two
-----------

Another paragraph on a different topic about decoding strings and handling errors correctly in all cases.
"""


def test_chunker_respects_headings():
    chunks = data._chunk_doc("json", PAGE, target_words=1000)
    titles = [t for t, _ in chunks]
    assert titles == ["json | Section one", "json | Section two"]
    assert "skip_keys" in chunks[0][1]


def test_load_dataset_beir_layout(tmp_path, monkeypatch):
    d = tmp_path / "toy"
    (d / "qrels").mkdir(parents=True)
    (d / "corpus.jsonl").write_text("\n".join(json.dumps({"_id": i, "title": "", "text": f"doc {i}"}) for i in "ab"))
    (d / "queries.jsonl").write_text(json.dumps({"_id": "q1", "text": "doc a?"}))
    (d / "qrels" / "test.tsv").write_text("query-id\tcorpus-id\tscore\nq1\ta\t1\nq1\tb\t0\n")
    monkeypatch.setattr(data, "_dataset_dir", lambda name: d)
    ds = data.load_dataset("toy")
    assert ds.doc_ids == ["a", "b"]
    assert ds.qrels["test"] == {"q1": {"a": 1}}  # zero-score labels dropped
    assert ds.split_queries("test") == [("q1", "doc a?")]


def test_surface_features_and_qtype():
    f = surface_features("Where is ERR_4012 raised in config.py since 2023?")
    assert f["has_ident"] == 1 and f["has_number"] == 1 and f["is_question"] == 1
    assert question_type("How do I x") == "how"
    assert question_type("Vitamin D lowers risk") == "statement"


def test_feature_extractor_without_embeddings():
    import numpy as np

    fx = FeatureExtractor(BM25Index(["alpha beta", "beta gamma"]), groups=("surface", "qtype", "idf"))
    qs = ["alpha?", "how does beta work", "gamma delta"]
    fx.fit(qs, np.zeros((3, 1)))
    X = fx.transform(qs, np.zeros((3, 1)))
    assert X.shape == (3, len(fx.names)) and np.allclose(X[:, -1], 1)
