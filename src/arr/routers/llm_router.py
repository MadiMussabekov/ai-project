"""Zero-shot LLM router: a local LLM reads the question and picks a tool.

Owner: Shyngys Utzhanov.

A tool-use agent with no training. Its own decision time (one LLM call)
is counted as routing overhead, which is the honest cost of this design.
Decisions are cached on disk so experiments can be re-run quickly.
"""
from __future__ import annotations

import json
import time

import numpy as np

from .. import llm
from ..config import ACTIONS, CACHE
from . import Router

SYSTEM = (
    "You are a routing agent in a search system. For each question choose ONE retrieval tool:\n"
    "- bm25: keyword search. Best when the question contains exact names, identifiers, "
    "function or file names, error codes, numbers or rare technical terms.\n"
    "- dense: semantic embedding search. Best for paraphrased, conceptual or natural-language "
    "questions where the wording may differ from the documents.\n"
    "- hybrid: runs both and fuses them. Most robust for mixed questions, but the slowest.\n"
    'Answer with JSON only: {"action": "bm25" | "dense" | "hybrid", "reason": "<max 12 words>"}'
)


class LLMRouter(Router):
    name = "llm-zero-shot"

    def __init__(self, cache_name: str | None = None):
        self.cache_path = CACHE / f"llm_router_{cache_name}.json" if cache_name else None
        self.cache: dict[str, dict] = {}
        if self.cache_path and self.cache_path.exists():
            self.cache = json.loads(self.cache_path.read_text(encoding="utf-8"))
        self.ms: list[float] = []

    def decide(self, text: str) -> dict:
        """{'action', 'reason', 'ms'} for one question (cached)."""
        if text in self.cache:
            return self.cache[text]
        t0 = time.perf_counter()
        ans = llm.chat_json(f"Question: {text}", system=SYSTEM, max_tokens=60)
        ms = (time.perf_counter() - t0) * 1000
        action = str(ans.get("action", "")).strip().lower()
        if action not in ACTIONS:  # unparsable answer -> safe default
            action, ans["reason"] = "hybrid", f"fallback (model said {action!r})"
        out = {"action": action, "reason": str(ans.get("reason", ""))[:120], "ms": ms}
        self.cache[text] = out
        return out

    def choose(self, X, texts):
        from tqdm import tqdm

        decisions = [self.decide(t) for t in tqdm(texts, desc="llm router", disable=len(texts) < 20)]
        if self.cache_path:
            self.cache_path.write_text(json.dumps(self.cache, indent=0), encoding="utf-8")
        self.ms = [d["ms"] for d in decisions]
        self._overhead_ms = float(np.mean(self.ms)) if self.ms else 0.0
        return np.array([ACTIONS.index(d["action"]) for d in decisions])

    def per_query_overhead(self) -> np.ndarray:
        return np.asarray(self.ms)

    def explain(self, x, text):
        return self.decide(text)["reason"]
