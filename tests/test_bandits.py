"""Tests for bandit agents and Q-learning. Owner: Madi Mussabekov."""
import numpy as np
import pandas as pd

from arr.bandits import LinUCB, LinEpsilonGreedy, EpsilonGreedy, _LinearModels, replay
from arr.qlearning import QRouter


def _linear_problem(n=2000, d=4, seed=0):
    rng = np.random.default_rng(seed)
    X = np.c_[rng.normal(size=(n, d - 1)), np.ones(n)]
    theta = rng.normal(size=(3, d))
    R = X @ theta.T + rng.normal(0, 0.05, size=(n, 3))
    return X, R


def test_sherman_morrison_matches_direct_inverse():
    rng = np.random.default_rng(1)
    m = _LinearModels(3, 4, reg=1.0)
    A = np.eye(4)
    for _ in range(50):
        x = rng.normal(size=4)
        m.update(x, 1, 1.0)
        A += np.outer(x, x)
    assert np.allclose(m.A_inv[1], np.linalg.inv(A), atol=1e-8)


def test_linucb_beats_random_and_context_free():
    X, R = _linear_problem()
    order = np.arange(len(X))
    lin = replay(LinUCB(3, X.shape[1], alpha=0.5), X, R, order)
    eps = replay(EpsilonGreedy(3, eps=0.1), X, R, order)
    random_regret = (R.max(1) - R.mean(1)).sum()
    assert lin["regret"][-1] < 0.2 * random_regret
    assert lin["regret"][-1] < eps["regret"][-1]
    # regret should grow slower in the second half (agent has learned)
    half = len(order) // 2
    assert lin["regret"][-1] - lin["regret"][half] < lin["regret"][half]


def test_lin_eps_greedy_learns():
    X, R = _linear_problem(seed=3)
    agent = LinEpsilonGreedy(3, X.shape[1], eps=0.05)
    replay(agent, X, R, np.arange(len(X)))
    acc = np.mean([agent.greedy(x) == r.argmax() for x, r in zip(X[-500:], R[-500:])])
    assert acc > 0.85


def test_qlearning_learns_cascade():
    # BM25 is fast; when its margin is high it is right, when low only hybrid is right.
    n = 400
    rng = np.random.default_rng(0)
    margin = rng.random(n)
    good = margin > 0.5
    t = pd.DataFrame({
        "query": ["some question words"] * n,
        "bm25_ndcg": good.astype(float), "dense_ndcg": 0.2, "hybrid_ndcg": 1.0,
        "bm25_ms": 1.0, "dense_ms": 20.0, "hybrid_ms": 25.0,
        "bm25_margin": margin, "dense_margin": rng.random(n),
        "bm25_prf_ndcg": 0.0, "bm25_prf_ms": 2.0, "dense_prf_ndcg": 0.2, "dense_prf_ms": 1.0,
        "t_bm25": 1.0, "t_embed": 18.0, "t_dense": 2.0, "t_fuse": 0.5,
    })
    q = QRouter(lam=0.5, epochs=50, eps=0.2, seed=0).fit(t)
    m, nd, lat, paths = q.evaluate(t)
    always_hybrid = 1.0 - 0.5 * 25 / 100
    assert m["reward"] > always_hybrid      # cascade beats always-hybrid
    assert "bm25" in paths and "bm25->hybrid" in paths
