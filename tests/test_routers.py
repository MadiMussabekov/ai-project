"""Tests for the rule-based and classifier routers. Owner: Aslanbek Assylbekov."""
import numpy as np
import pandas as pd

from arr.retrieval import BM25Index
from arr.routers.classifier import ClassifierRouter
from arr.routers.rules import BM25, DENSE, HYBRID, RuleRouter

DOCS = ["json.dumps converts objects to strings", "paths and files in pathlib",
        "running tasks concurrently with asyncio", "an unusual term zyxwvut appears here",
        "logging setup", "regular expressions", "csv files", "sqlite database", "socket servers"]


def test_rules_fire_in_order():
    r = RuleRouter(BM25Index(DOCS))
    assert r.rule("Where is json.dumps defined?")[0] == BM25          # R1 identifier
    assert r.rule("ERR_4012 meaning")[0] == BM25                       # R1 error code
    assert r.rule("zyxwvut")[0] == BM25                                # R2 rare short term
    assert r.rule("How can I run many slow jobs at once without blocking?")[0] == DENSE  # R3
    assert r.rule("tasks with files and paths for logging in sqlite")[0] == HYBRID                     # R4
    assert "R1" in r.explain(None, "use os.path.join")


def test_classifier_learns_separable_labels():
    rng = np.random.default_rng(0)
    n = 300
    X = np.c_[rng.normal(size=(n, 2)), np.ones(n)]
    best = (X[:, 0] > 0).astype(int)  # bm25 if x0<=0, dense if x0>0
    t = pd.DataFrame({
        "bm25_ndcg": 1.0 - best, "dense_ndcg": best.astype(float), "hybrid_ndcg": 0.5,
        "bm25_ms": 1.0, "dense_ms": 10.0, "hybrid_ms": 12.0,
    })
    clf = ClassifierRouter().fit(X, t, lam=0.0)
    acc = (clf.choose(X, [""] * n) == best).mean()
    assert acc > 0.95


def test_classifier_constant_label():
    X = np.ones((5, 2))
    t = pd.DataFrame({"bm25_ndcg": [1.0] * 5, "dense_ndcg": 0.0, "hybrid_ndcg": 0.0,
                      "bm25_ms": 1.0, "dense_ms": 2.0, "hybrid_ms": 3.0})
    clf = ClassifierRouter().fit(X, t, 0.0)
    assert list(clf.choose(X, [""] * 5)) == [0] * 5
