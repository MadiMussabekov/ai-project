"""Tests for metrics, reward and statistics. Owner: Azat Abutalifov."""
import math

import numpy as np
import pandas as pd

from arr.evaluation import (evaluate_choices, mrr_at_k, ndcg_at_k, oracle_actions, paired_bootstrap,
                            recall_at_k, reward_matrix, wilcoxon_p)


def test_ndcg_perfect_and_known_value():
    rel = {"a": 1, "b": 1}
    assert ndcg_at_k(["a", "b", "c"], rel) == 1.0
    # relevant doc at rank 2 only: (1/log2 3) / (1 + 1/log2 3)
    expected = (1 / math.log2(3)) / (1 + 1 / math.log2(3))
    assert abs(ndcg_at_k(["c", "a"], rel) - expected) < 1e-9
    assert ndcg_at_k(["x", "y"], rel) == 0.0


def test_recall_and_mrr():
    rel = {"a": 1, "b": 1}
    assert recall_at_k(["a", "x", "y", "z", "w", "b"], rel, k=5) == 0.5
    assert mrr_at_k(["x", "y", "a"], rel) == 1 / 3


def _table():
    return pd.DataFrame({
        "bm25_ndcg": [1.0, 0.0, 0.5], "dense_ndcg": [0.0, 1.0, 0.5], "hybrid_ndcg": [1.0, 1.0, 0.5],
        "bm25_recall": [1, 0, 1], "dense_recall": [0, 1, 1], "hybrid_recall": [1, 1, 1],
        "bm25_mrr": [1, 0, .5], "dense_mrr": [0, 1, .5], "hybrid_mrr": [1, 1, .5],
        "bm25_ms": [1.0, 1.0, 1.0], "dense_ms": [20.0, 20.0, 20.0], "hybrid_ms": [22.0, 22.0, 22.0],
    })


def test_reward_and_oracle_respect_latency():
    t = _table()
    R = reward_matrix(t, lam=0.5)
    assert np.isclose(R[0, 0], 1.0 - 0.5 * 1 / 100)
    # Q1: bm25 ties hybrid on quality but is faster -> bm25. Q2: hybrid beats bm25 -> dense is
    # as good and faster than hybrid -> dense. Q3: all equal quality -> fastest (bm25).
    assert list(oracle_actions(t, 0.5)) == [0, 1, 0]
    assert list(oracle_actions(t, 0.0)) == [0, 1, 0]


def test_evaluate_choices_shares_and_overhead():
    t = _table()
    m = evaluate_choices(t, np.array([2, 2, 2]), lam=0.0, overhead_ms=5.0)
    assert m["share_hybrid"] == 1.0 and abs(m["lat_mean"] - 27.0) < 1e-9
    assert abs(m["ndcg"] - (1 + 1 + 0.5) / 3) < 1e-9


def test_bootstrap_ci_contains_true_mean_and_wilcoxon():
    rng = np.random.default_rng(0)
    a = rng.normal(0.5, 0.1, 500)
    b = a - 0.05 + rng.normal(0, 0.01, 500)
    mean, lo, hi = paired_bootstrap(a, b)
    assert lo < 0.05 < hi and lo > 0
    assert wilcoxon_p(a, b) < 1e-6
    assert wilcoxon_p(a, a) == 1.0
