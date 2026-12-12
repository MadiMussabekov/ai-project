"""Warm latency of embedding one query with TWO Ollama models: sequential vs concurrent (2 threads).

usage: python pair_latency.py MODEL1 MODEL2
"""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests

from common import CACHE, DS
from ollama_embed import PREFIX

URL = "http://localhost:11434/api/embed"
m1, m2 = sys.argv[1], sys.argv[2]
sess = {m1: requests.Session(), m2: requests.Session()}


def emb(m, q):
    r = sess[m].post(URL, json={"model": m, "input": [PREFIX[m][0] + q], "truncate": True, "keep_alive": "30m"})
    r.raise_for_status()
    return r.json()["embeddings"][0]


qs = DS("scifact").queries[:210]
pool = ThreadPoolExecutor(2)
for q in qs[:10]:
    emb(m1, q), emb(m2, q)
res = {"pair": f"{m1}+{m2}"}
for mode in ("sequential", "concurrent"):
    ts = []
    for q in qs[10:]:
        t0 = time.perf_counter()
        if mode == "sequential":
            emb(m1, q), emb(m2, q)
        else:
            a, b = pool.submit(emb, m1, q), pool.submit(emb, m2, q)
            a.result(), b.result()
        ts.append((time.perf_counter() - t0) * 1000)
    res[mode] = {"mean_ms": float(np.mean(ts)), "median_ms": float(np.median(ts)), "p95_ms": float(np.percentile(ts, 95))}
print(json.dumps(res))
(CACHE / f"pairlat_{m1}_{m2}.json".replace(":", "_")).write_text(json.dumps(res))
