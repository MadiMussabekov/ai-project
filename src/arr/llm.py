"""Thin client for the local Ollama server (embeddings and chat).

Owner: Altair Kabdrakhmanov (retrieval backends and answer generation).
No paid APIs: everything runs on the local GPU.
"""
from __future__ import annotations

import json
import time

import numpy as np
import requests

from .config import EMBED_MODEL, LLM_MODEL, OLLAMA_URL

# nomic-embed-text expects task prefixes; other models ignore them.
DOC_PREFIX = "search_document: "
QUERY_PREFIX = "search_query: "

_session = requests.Session()


def embed(texts: list[str], model: str = EMBED_MODEL, prefix: str = "") -> np.ndarray:
    """Return L2-normalised float32 embeddings, one row per text."""
    payload = {"model": model, "input": [prefix + (t.strip() or ".") for t in texts], "truncate": True}
    r = _session.post(f"{OLLAMA_URL}/api/embed", json=payload, timeout=600)
    if r.status_code == 400 and len(texts) > 1:
        # One bad input fails the whole batch: embed one by one instead.
        return np.vstack([embed([t], model, prefix) for t in texts])
    if r.status_code == 400:
        # Single text still rejected (e.g. too many tokens): retry shorter.
        if len(texts[0]) > 200:
            return embed([texts[0][: len(texts[0]) // 2]], model, prefix)
        raise RuntimeError(f"Ollama refused text {texts[0][:80]!r}: {r.text}")
    r.raise_for_status()
    vecs = np.asarray(r.json()["embeddings"], dtype=np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12
    return vecs


def embed_query(text: str) -> tuple[np.ndarray, float]:
    """Embed one query. Returns (vector, latency in ms)."""
    t0 = time.perf_counter()
    v = embed([text], prefix=QUERY_PREFIX)[0]
    return v, (time.perf_counter() - t0) * 1000


def chat(prompt: str, system: str | None = None, json_mode: bool = False,
         temperature: float = 0.0, max_tokens: int = 512, model: str = LLM_MODEL) -> str:
    """One-turn chat with the local LLM. Deterministic by default."""
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {"temperature": temperature, "num_predict": max_tokens, "seed": 42},
    }
    if json_mode:
        payload["format"] = "json"
    r = _session.post(f"{OLLAMA_URL}/api/chat", json=payload, timeout=600)
    r.raise_for_status()
    return r.json()["message"]["content"]


def chat_json(prompt: str, system: str | None = None, **kw) -> dict:
    """Chat and parse a JSON object answer; returns {} if parsing fails."""
    text = chat(prompt, system=system, json_mode=True, **kw)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {}


def is_up() -> bool:
    """True if the Ollama server answers."""
    try:
        return _session.get(f"{OLLAMA_URL}/api/tags", timeout=3).ok
    except requests.RequestException:
        return False
