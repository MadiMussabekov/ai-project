"""Routers: policies pi(x) -> action. Shared base class plus fixed baselines.

Base class and fixed routers: Madi Mussabekov (integration).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import ACTIONS
from ..evaluation import oracle_actions


class Router:
    """A routing policy. Subclasses implement choose(); learners also fit().

    uses_embedding: True if the router needs the query embedding to decide.
    Then the embedding call is part of its decision cost when it picks BM25.
    """

    name = "router"
    uses_embedding = False

    def fit(self, X: np.ndarray, table: pd.DataFrame, lam: float) -> "Router":
        return self

    def choose(self, X: np.ndarray, texts: list[str]) -> np.ndarray:
        raise NotImplementedError

    def explain(self, x: np.ndarray, text: str) -> str:
        return ""

    def overhead_ms(self) -> float:
        """Mean decision time per question measured in the last choose() call."""
        return getattr(self, "_overhead_ms", 0.0)


class FixedRouter(Router):
    """Always the same action (always-BM25 / always-dense / always-hybrid)."""

    def __init__(self, action: str):
        self.action = ACTIONS.index(action)
        self.name = f"always-{action}"

    def choose(self, X, texts):
        return np.full(len(texts), self.action)

    def explain(self, x, text):
        return "fixed baseline"


class RandomRouter(Router):
    name = "random"

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def choose(self, X, texts):
        return self.rng.integers(0, len(ACTIONS), size=len(texts))


class OracleRouter(Router):
    """Upper bound: knows the best action of every question (cheats on purpose)."""

    name = "oracle"

    def __init__(self, table: pd.DataFrame, lam: float):
        self.best = oracle_actions(table, lam)

    def choose(self, X, texts):
        return self.best
