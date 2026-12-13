"""Tests for the zero-shot LLM router (LLM mocked). Owner: Shyngys Utzhanov."""
import numpy as np

from arr.routers import llm_router


def test_parses_action_and_falls_back(monkeypatch):
    answers = iter([{"action": "BM25", "reason": "identifier"}, {"action": "keyword"}, {}])
    monkeypatch.setattr(llm_router.llm, "chat_json", lambda *a, **k: next(answers))
    r = llm_router.LLMRouter()
    out = r.choose(None, ["json.dumps?", "weird", "empty"])
    assert list(out) == [0, 2, 2]               # bm25, fallback hybrid, fallback hybrid
    assert "fallback" in r.decide("weird")["reason"]
    assert len(r.per_query_overhead()) == 3 and np.all(r.per_query_overhead() >= 0)


def test_cache_avoids_second_call(monkeypatch):
    calls = []

    def fake(*a, **k):
        calls.append(1)
        return {"action": "dense", "reason": "conceptual"}

    monkeypatch.setattr(llm_router.llm, "chat_json", fake)
    r = llm_router.LLMRouter()
    r.choose(None, ["q1", "q1", "q1"])
    assert len(calls) == 1
