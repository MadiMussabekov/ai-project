"""Embed corpus + train queries with an Ollama model and benchmark warm query latency.

usage: python ollama_embed.py MODEL DATASET [--bench]
Caches cache/{ds}_{model}_docs.npy and cache/{ds}_{model}_qtrain.npy, bench -> cache/lat_{model}.json
"""
import json
import sys
import time

import numpy as np
import requests

from common import CACHE, DS

URL = "http://localhost:11434/api/embed"
PREFIX = {  # (query prefix, doc prefix)
    "nomic-embed-text": ("search_query: ", "search_document: "),
    "mxbai-embed-large": ("Represent this sentence for searching relevant passages: ", ""),
    "snowflake-arctic-embed2": ("query: ", ""),
    "embeddinggemma": ("task: search result | query: ", "title: none | text: "),
    "granite-embedding:30m": ("", ""),
}
S = requests.Session()


def embed(texts, model, keep="30m"):
    r = S.post(URL, json={"model": model, "input": [t.strip() or "." for t in texts], "truncate": True,
                          "keep_alive": keep}, timeout=600)
    if r.status_code == 400 and len(texts) > 1:
        return np.vstack([embed([t], model) for t in texts])
    if r.status_code == 400:
        return embed([texts[0][: len(texts[0]) // 2]], model)
    r.raise_for_status()
    v = np.asarray(r.json()["embeddings"], dtype=np.float32)
    return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-12)


def safe(m):
    return m.replace(":", "_")


def main():
    model, name = sys.argv[1], sys.argv[2]
    qp, dp = PREFIX[model]
    ds = DS(name)
    dpath = CACHE / f"{name}_{safe(model)}_docs.npy"
    if not dpath.exists():
        texts = [dp + ds.doc_text(i)[:2000] for i in range(len(ds.doc_ids))]
        t0 = time.time()
        parts = []
        for s in range(0, len(texts), 64):
            parts.append(embed(texts[s:s + 64], model))
            if s % 6400 == 0:
                print(f"  {s}/{len(texts)} {time.time() - t0:.0f}s", flush=True)
        np.save(dpath, np.vstack(parts))
        print(f"{model} {name}: docs {len(texts)} in {time.time() - t0:.0f}s", flush=True)
    qpath = CACHE / f"{name}_{safe(model)}_qtrain.npy"
    if not qpath.exists():
        np.save(qpath, np.vstack([embed([qp + q], model) for q in ds.queries]))
    if "--bench" in sys.argv:
        qs = ds.queries[:210]
        for q in qs[:10]:
            embed([qp + q], model)
        lat = []
        for q in qs[10:210]:
            t0 = time.perf_counter()
            embed([qp + q], model)
            lat.append((time.perf_counter() - t0) * 1000)
        lat = np.array(lat)
        res = {"model": model, "dataset": name, "n": len(lat), "median_ms": float(np.median(lat)),
               "mean_ms": float(lat.mean()), "p95_ms": float(np.percentile(lat, 95))}
        print(json.dumps(res), flush=True)
        (CACHE / f"lat_{safe(model)}_{name}.json").write_text(json.dumps(res))


if __name__ == "__main__":
    main()
