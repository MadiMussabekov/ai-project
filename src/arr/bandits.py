"""Contextual-bandit agents that learn routing online from reward.

Owner: Madi Mussabekov.

Setting: at each step t a question arrives with context x_t; the agent
picks an action a_t in {BM25, dense, hybrid}; the environment (the oracle
table replay) returns ONLY r_t = r(q_t, a_t). Learning from partial
feedback is what makes this a bandit and not supervised learning.

Agents
  EpsilonGreedy     - context-free; explores with prob. eps, else best mean.
  LinEpsilonGreedy  - one ridge-regression reward model per action + eps exploration.
  LinUCB            - Li et al. (WWW 2010), disjoint model:
                      a_t = argmax_a  theta_a^T x + alpha * sqrt(x^T A_a^{-1} x)
                      The bonus is large for contexts unlike those seen so far,
                      so the agent explores where it is uncertain.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from .config import ACTIONS, SEED
from .evaluation import reward_matrix
from .routers import Router


class EpsilonGreedy:
    """Context-free epsilon-greedy over action means (ignores x)."""

    def __init__(self, n_actions: int, eps: float = 0.1, seed: int = SEED):
        self.eps = eps
        self.n = np.zeros(n_actions)
        self.mean = np.zeros(n_actions)
        self.rng = np.random.default_rng(seed)

    def scores(self, x):
        return self.mean.copy()

    def select(self, x):
        if self.rng.random() < self.eps:
            return int(self.rng.integers(len(self.n)))
        return int(np.argmax(self.mean))

    def greedy(self, x):
        return int(np.argmax(self.mean))

    def update(self, x, a, r):
        self.n[a] += 1
        self.mean[a] += (r - self.mean[a]) / self.n[a]


class _LinearModels:
    """Per-action ridge regression r ~ theta_a . x kept in closed form.

    A_a = reg*I + sum x x^T, b_a = sum r x, theta_a = A_a^{-1} b_a.
    A_a^{-1} is updated with the Sherman-Morrison formula (O(d^2) per step).
    """

    def __init__(self, n_actions: int, dim: int, reg: float = 1.0):
        self.A_inv = np.stack([np.eye(dim) / reg for _ in range(n_actions)])
        self.b = np.zeros((n_actions, dim))

    def theta(self) -> np.ndarray:
        return np.einsum("aij,aj->ai", self.A_inv, self.b)

    def update(self, x, a, r):
        Ax = self.A_inv[a] @ x
        self.A_inv[a] -= np.outer(Ax, Ax) / (1.0 + x @ Ax)
        self.b[a] += r * x


class LinEpsilonGreedy(_LinearModels):
    def __init__(self, n_actions: int, dim: int, eps: float = 0.1, reg: float = 1.0, seed: int = SEED):
        super().__init__(n_actions, dim, reg)
        self.eps = eps
        self.rng = np.random.default_rng(seed)

    def scores(self, x):
        return self.theta() @ x

    def select(self, x):
        if self.rng.random() < self.eps:
            return int(self.rng.integers(len(self.b)))
        return int(np.argmax(self.scores(x)))

    def greedy(self, x):
        return int(np.argmax(self.scores(x)))


class LinUCB(_LinearModels):
    def __init__(self, n_actions: int, dim: int, alpha: float = 0.5, reg: float = 1.0, seed: int = SEED):
        super().__init__(n_actions, dim, reg)
        self.alpha = alpha
        self.rng = np.random.default_rng(seed)

    def bonus(self, x):
        return self.alpha * np.sqrt(np.einsum("i,aij,j->a", x, self.A_inv, x))

    def scores(self, x):
        return self.theta() @ x

    def select(self, x):
        ucb = self.scores(x) + self.bonus(x)
        best = np.flatnonzero(np.isclose(ucb, ucb.max()))
        return int(self.rng.choice(best))  # random tie-break at the start

    def greedy(self, x):
        return int(np.argmax(self.scores(x)))


def make_agent(kind: str, dim: int, seed: int = SEED, **kw):
    n = len(ACTIONS)
    if kind == "eps-greedy":
        return EpsilonGreedy(n, eps=kw.get("eps", 0.1), seed=seed)
    if kind == "lin-eps-greedy":
        return LinEpsilonGreedy(n, dim, eps=kw.get("eps", 0.1), reg=kw.get("reg", 1.0), seed=seed)
    if kind == "linucb":
        return LinUCB(n, dim, alpha=kw.get("alpha", 0.5), reg=kw.get("reg", 1.0), seed=seed)
    raise ValueError(kind)


def replay(agent, X: np.ndarray, R: np.ndarray, order: np.ndarray) -> dict[str, np.ndarray]:
    """Online replay over the oracle table: the agent sees only r(q, a_t).

    Returns chosen actions, received rewards and cumulative regret
    (oracle reward minus received reward, summed over time).
    """
    chosen = np.empty(len(order), dtype=int)
    got = np.empty(len(order))
    for t, i in enumerate(order):
        a = agent.select(X[i])
        r = R[i, a]
        agent.update(X[i], a, r)
        chosen[t], got[t] = a, r
    best = R[order].max(axis=1)
    return {"chosen": chosen, "reward": got, "regret": np.cumsum(best - got)}


class BanditRouter(Router):
    """Wraps a bandit: learns online on the train stream, then acts greedily.

    Evaluation on the test split uses the frozen greedy policy, so it is
    scored on questions it never saw, like the supervised classifier.
    """

    def __init__(self, kind: str, uses_embedding: bool = True, epochs: int = 1, seed: int = SEED, **kw):
        self.kind, self.kw, self.epochs, self.seed = kind, kw, epochs, seed
        self.uses_embedding = uses_embedding and kind != "eps-greedy"
        self.name = kind
        self.agent = None
        self.history: dict[str, np.ndarray] = {}

    def fit(self, X, table: pd.DataFrame, lam: float):
        R = reward_matrix(table, lam)
        rng = np.random.default_rng(self.seed)
        self.agent = make_agent(self.kind, X.shape[1], seed=self.seed, **self.kw)
        hist = []
        for _ in range(self.epochs):
            hist.append(replay(self.agent, X, R, rng.permutation(len(X))))
        self.history = {k: np.concatenate([h[k] for h in hist]) for k in hist[0]}
        if self.epochs > 1:  # regret must stay cumulative across epochs
            self.history["regret"] = np.cumsum(np.concatenate([np.diff(h["regret"], prepend=0) for h in hist]))
        return self

    def choose(self, X, texts):
        t0 = time.perf_counter()
        out = np.array([self.agent.greedy(x) for x in X])
        self._overhead_ms = (time.perf_counter() - t0) * 1000 / max(1, len(X))
        return out

    def explain(self, x, text):
        est = self.agent.scores(x)
        msg = ", ".join(f"r^({a})={v:+.3f}" for a, v in zip(ACTIONS, est))
        if isinstance(self.agent, LinUCB):
            msg += " | bonus " + ", ".join(f"{v:.3f}" for v in self.agent.bonus(x))
        return msg
