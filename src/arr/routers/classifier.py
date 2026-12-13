"""Supervised query classifier in the style of Adaptive-RAG.

Owner: Aslanbek Assylbekov.

Adaptive-RAG (Jeong et al., NAACL 2024) trains a small classifier on
automatically collected labels to pick a retrieval strategy by question
complexity. We keep the method - a small model on automatic labels - but
our label is "the best retriever for this question" taken from the oracle
table on the TRAIN split under the same reward (quality - lam * latency).
"""
from __future__ import annotations

import time

import numpy as np
from sklearn.linear_model import LogisticRegression

from ..config import ACTIONS
from ..evaluation import oracle_actions
from . import Router


class ClassifierRouter(Router):
    name = "classifier"

    def __init__(self, C: float = 1.0, uses_embedding: bool = True):
        self.C = C
        self.uses_embedding = uses_embedding
        self.model: LogisticRegression | None = None
        self.constant: int | None = None

    def fit(self, X, table, lam):
        y = oracle_actions(table, lam)
        if len(set(y)) == 1:              # degenerate: one action always best
            self.constant = int(y[0])
            return self
        # sklearn >= 1.10 renamed C to alpha = 1 / C; support both versions.
        try:
            model = LogisticRegression(alpha=1.0 / self.C, max_iter=5000)
        except TypeError:
            model = LogisticRegression(C=self.C, max_iter=5000)
        self.model = model.fit(X, y)
        return self

    def proba(self, X) -> np.ndarray:
        if self.constant is not None:
            p = np.zeros((len(X), len(ACTIONS)))
            p[:, self.constant] = 1
            return p
        p = np.zeros((len(X), len(ACTIONS)))
        p[:, self.model.classes_] = self.model.predict_proba(X)
        return p

    def choose(self, X, texts):
        t0 = time.perf_counter()
        out = self.proba(X).argmax(axis=1)
        self._overhead_ms = (time.perf_counter() - t0) * 1000 / max(1, len(X))
        return out

    def explain(self, x, text):
        p = self.proba(x[None, :])[0]
        return ", ".join(f"P({a})={v:.2f}" for a, v in zip(ACTIONS, p))


class RewardRegressionRouter(Router):
    """Cost-sensitive alternative to the hard-label classifier.

    Hard oracle labels throw information away: when all actions tie (40-58 %
    of training questions) the label is simply "the fastest one". Here one
    ridge regression per action predicts the reward itself from FULL
    information (every action's reward on every train question), and the
    router picks the largest prediction. It is the best a linear policy on
    our features can do offline, so it separates "the bandit learns badly"
    from "the features cannot predict the winner".
    """

    name = "reward-regression"

    def __init__(self, alpha: float = 100.0, uses_embedding: bool = True):
        from sklearn.linear_model import Ridge

        self.alpha = alpha
        self.uses_embedding = uses_embedding
        self.models = [Ridge(alpha=alpha) for _ in ACTIONS]

    def fit(self, X, table, lam):
        from ..evaluation import reward_matrix

        R = reward_matrix(table, lam)
        for k, m in enumerate(self.models):
            m.fit(X, R[:, k])
        return self

    def predict(self, X) -> np.ndarray:
        return np.column_stack([m.predict(X) for m in self.models])

    def choose(self, X, texts):
        t0 = time.perf_counter()
        out = self.predict(X).argmax(axis=1)
        self._overhead_ms = (time.perf_counter() - t0) * 1000 / max(1, len(X))
        return out

    def explain(self, x, text):
        return ", ".join(f"r^({a})={v:+.3f}" for a, v in zip(ACTIONS, self.predict(x[None, :])[0]))
