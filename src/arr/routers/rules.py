"""Rule-based reflex agent: hand-written if-then rules, no learning.

Owner: Aslanbek Assylbekov.

A simple reflex agent (AIMA ch. 2): it maps the current percept (the
question) straight to an action through condition-action rules.
"""
from __future__ import annotations

import time

import numpy as np

from ..config import ACTIONS
from ..features import idf_features, surface_features
from ..retrieval import BM25Index
from . import Router

BM25, DENSE, HYBRID = (ACTIONS.index(a) for a in ("bm25", "dense", "hybrid"))


class RuleRouter(Router):
    name = "rules"

    def __init__(self, bm25: BM25Index, rare_idf: float = 0.75, short_words: int = 6, long_words: int = 7):
        self.bm25 = bm25
        self.rare_idf = rare_idf        # normalised IDF above which a term counts as "rare"
        self.short_words = short_words  # short keyword-style query
        self.long_words = long_words    # long natural-language question

    def rule(self, text: str) -> tuple[int, str]:
        """Return (action, which rule fired)."""
        s = surface_features(text)
        n_words = len(text.split())
        # R1: an exact identifier / file name / error code -> keyword search.
        if s["has_ident"]:
            return BM25, "R1 identifier detected"
        f = idf_features(text, self.bm25)
        # R2: short query with a very rare term (a name, a code) -> keyword search.
        if n_words <= self.short_words and f["max_idf"] >= self.rare_idf:
            return BM25, "R2 short query with rare term"
        # R3: long natural-language question with how/why/what -> embeddings.
        if n_words >= self.long_words and (s["q_how"] or s["q_why"] or s["q_what"]):
            return DENSE, "R3 conceptual question"
        # R4: anything else is mixed or unclear -> the robust default.
        return HYBRID, "R4 mixed or unclear"

    def choose(self, X, texts):
        t0 = time.perf_counter()
        out = np.array([self.rule(t)[0] for t in texts])
        self._overhead_ms = (time.perf_counter() - t0) * 1000 / max(1, len(texts))
        return out

    def explain(self, x, text):
        return self.rule(text)[1]
