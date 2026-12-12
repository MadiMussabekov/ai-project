"""Extension: multi-step routing as an MDP solved with tabular Q-learning.

Owner: Madi Mussabekov.

Episode (at most two decisions per question):
  step 0, state (0, ident, long, -)        actions: BM25 | DENSE | HYBRID
  step 1, state (1, ident, long, conf, a0) actions: STOP | REFORMULATE | ESCALATE
      conf = how confident the first retriever looks (score margin of its
             top-1 over top-2, binned into low/mid/high on train data)
      REFORMULATE = pseudo-relevance feedback with the same retriever
      ESCALATE    = also run the other retriever and fuse (= hybrid); the
                    stage already run is reused, so it costs only the rest
  HYBRID at step 0 ends the episode.
Reward: 0 for the first step; at the end nDCG@10 - lam * total_ms / 100.
Q-learning update (gamma = 1):
  Q(s,a) <- Q(s,a) + alpha * (r + max_a' Q(s',a') - Q(s,a))
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd

from .config import SEED
from .features import surface_features

FIRST = ("bm25", "dense", "hybrid")
SECOND = ("stop", "reformulate", "escalate")


def outcome(row, a0: str, a1: str | None) -> tuple[float, float, str]:
    """(nDCG@10, total latency ms, path label) of one episode, read from the oracle table."""
    if a0 == "hybrid" or a1 is None or a1 == "stop":
        return row[f"{a0}_ndcg"], row[f"{a0}_ms"], a0
    if a1 == "reformulate":
        return row[f"{a0}_prf_ndcg"], row[f"{a0}_ms"] + row[f"{a0}_prf_ms"], f"{a0}->prf"
    # escalate: add the missing stages to reach the hybrid ranking
    extra = row["t_embed"] + row["t_dense"] + row["t_fuse"] if a0 == "bm25" else row["t_bm25"] + row["t_fuse"]
    return row["hybrid_ndcg"], row[f"{a0}_ms"] + extra, f"{a0}->hybrid"


class QRouter:
    """Tabular Q-learning agent for the two-step routing MDP."""

    name = "q-learning"

    def __init__(self, lam: float, alpha: float = 0.1, eps: float = 0.2, epochs: int = 30,
                 long_words: int = 8, seed: int = SEED):
        self.lam, self.alpha, self.eps, self.epochs = lam, alpha, eps, epochs
        self.long_words = long_words
        self.rng = np.random.default_rng(seed)
        self.Q: dict[tuple, np.ndarray] = defaultdict(lambda: np.zeros(3))
        self.cuts: dict[str, np.ndarray] = {}
        self.returns: list[float] = []

    # ---------------------------------------------------------------- states
    def s0(self, row) -> tuple:
        f = surface_features(row["query"])
        return (0, int(f["has_ident"]), int(len(row["query"].split()) >= self.long_words))

    def s1(self, row, a0: str) -> tuple:
        conf = int(np.searchsorted(self.cuts[a0], row[f"{a0}_margin"]))
        return (1, *self.s0(row)[1:], conf, a0)

    def _pick(self, s, explore: bool) -> int:
        if explore and self.rng.random() < self.eps:
            return int(self.rng.integers(3))
        q = self.Q[s]
        return int(self.rng.choice(np.flatnonzero(np.isclose(q, q.max()))))

    def _reward(self, ndcg, ms):
        return ndcg - self.lam * ms / 100.0

    # -------------------------------------------------------------- learning
    def fit(self, table: pd.DataFrame) -> "QRouter":
        for a in ("bm25", "dense"):  # tertile cut points of the confidence margin
            self.cuts[a] = np.quantile(table[f"{a}_margin"], [1 / 3, 2 / 3])
        rows = table.to_dict("records")
        for _ in range(self.epochs):
            for i in self.rng.permutation(len(rows)):
                row = rows[i]
                s = self.s0(row)
                a0 = self._pick(s, explore=True)
                if FIRST[a0] == "hybrid":
                    r = self._reward(*outcome(row, "hybrid", None)[:2])
                    self.Q[s][a0] += self.alpha * (r - self.Q[s][a0])
                else:
                    s2 = self.s1(row, FIRST[a0])
                    a1 = self._pick(s2, explore=True)
                    r = self._reward(*outcome(row, FIRST[a0], SECOND[a1])[:2])
                    self.Q[s2][a1] += self.alpha * (r - self.Q[s2][a1])
                    self.Q[s][a0] += self.alpha * (self.Q[s2].max() - self.Q[s][a0])
                self.returns.append(r)
        return self

    # ------------------------------------------------------------- inference
    def run(self, row) -> tuple[float, float, str]:
        a0 = FIRST[self._pick(self.s0(row), explore=False)]
        if a0 == "hybrid":
            return outcome(row, a0, None)
        a1 = SECOND[self._pick(self.s1(row, a0), explore=False)]
        return outcome(row, a0, a1)

    def evaluate(self, table: pd.DataFrame) -> tuple[dict[str, float], np.ndarray, np.ndarray, list[str]]:
        res = [self.run(r) for r in table.to_dict("records")]
        ndcg = np.array([r[0] for r in res])
        lat = np.array([r[1] for r in res])
        paths = [r[2] for r in res]
        out = {"ndcg": ndcg.mean(), "lat_mean": lat.mean(), "lat_p95": np.percentile(lat, 95),
               "reward": (ndcg - self.lam * lat / 100).mean()}
        for p in sorted(set(paths)):
            out[f"path_{p}"] = paths.count(p) / len(paths)
        return out, ndcg, lat, paths

    def policy_table(self) -> pd.DataFrame:
        rows = []
        for s, q in sorted(self.Q.items(), key=lambda kv: str(kv[0])):
            acts = FIRST if s[0] == 0 else SECOND
            rows.append({"state": str(s), **{a: round(float(v), 4) for a, v in zip(acts, q)},
                         "best": acts[int(np.argmax(q))]})
        return pd.DataFrame(rows)
