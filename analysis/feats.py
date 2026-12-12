"""Sanity-check the fusion reimplementation and cache post-retrieval features (train)."""
import time, pickle
import numpy as np
from lib import *
from arr.data import load_dataset
from arr.retrieval import BM25Index

for name in DS:
    c = load(name)
    t = c["table"]
    B = np.array([base_actions(r) for r in c["rows"]])
    T = t[["bm25_ndcg", "dense_ndcg", "hybrid_ndcg"]].to_numpy()
    print(name, "max|diff| vs table", np.abs(B - T).max(0).round(6))
    ds = load_dataset(name)
    bm25 = BM25Index([ds.doc_text(i) for i in range(len(ds.doc_ids))])
    t0 = time.perf_counter()
    F = feature_frame(c, bm25)
    print(name, "feature time per query (ms, python, incl. idf)", round((time.perf_counter() - t0) * 1000 / len(F), 3))
    F.to_pickle(OUT / f"feats_{name}.pkl")
