"""Shared helpers for the GPU option study. TRAIN split only.

Reads corpus.jsonl, queries.jsonl (only train qids are used), qrels/train.tsv and
data/cache/oracle_{ds}_train.csv. Never opens test files.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

PROJ = Path(__file__).resolve().parents[2]
WORK = Path(__file__).resolve().parent
CACHE = WORK / "cache"
CACHE.mkdir(exist_ok=True)
sys.path.insert(0, str(PROJ / "src"))

ALPHAS = np.round(np.arange(0, 1.0001, 0.05), 2)
DSETS = ("scifact", "fiqa", "pydocs")


def ds_dir(name):
    return PROJ / "data" / ("raw" if name in ("scifact", "fiqa") else "processed") / name


class DS:
    def __init__(self, name):
        self.name = name
        d = ds_dir(name)
        self.doc_ids, self.titles, self.texts = [], [], []
        with open(d / "corpus.jsonl", encoding="utf-8") as f:
            for line in f:
                o = json.loads(line)
                self.doc_ids.append(str(o["_id"]))
                self.titles.append(o.get("title", "") or "")
                self.texts.append(o.get("text", "") or "")
        self.did2i = {d_: i for i, d_ in enumerate(self.doc_ids)}
        qrels = {}
        with open(d / "qrels" / "train.tsv", encoding="utf-8") as f:
            r = csv.reader(f, delimiter="\t")
            next(r)
            for qid, did, s in r:
                if int(s) > 0:
                    qrels.setdefault(qid, {})[did] = int(s)
        # train qids = those of the project's oracle train table (MAX_TRAIN cap), filtered by train qrels
        import pandas as pd
        tab = pd.read_csv(PROJ / "data" / "cache" / f"oracle_{name}_train.csv", dtype={"qid": str})
        keep = tab["qid"].isin(set(qrels)).to_numpy()
        self.oracle_keep = keep
        self.table = tab[keep].reset_index(drop=True)
        self.qids = list(self.table["qid"])
        self.queries = list(self.table["query"])
        self.qrels = {q: qrels[q] for q in self.qids}
        # relevance as doc-index dicts
        self.rel = [{self.did2i[d_]: g for d_, g in self.qrels[q].items() if d_ in self.did2i} for q in self.qids]
        self.idcg = []
        for q in self.qids:
            ideal = sorted(self.qrels[q].values(), reverse=True)[:10]
            self.idcg.append(sum(g / math.log2(i + 2) for i, g in enumerate(ideal)))

    def doc_text(self, i):
        return f"{self.titles[i]}\n{self.texts[i]}".strip()

    def ndcg(self, qi, ranking):
        rel = self.rel[qi]
        dcg = sum(rel.get(int(d), 0) / math.log2(i + 2) for i, d in enumerate(ranking[:10]))
        return dcg / self.idcg[qi] if self.idcg[qi] > 0 else 0.0


def bm25_index(ds):
    from arr.retrieval import BM25Index
    path = CACHE / f"bm25_{ds.name}.pkl"
    import pickle
    if path.exists():
        return pickle.load(open(path, "rb"))
    b = BM25Index([ds.doc_text(i) for i in range(len(ds.doc_ids))])
    pickle.dump(b, open(path, "wb"))
    return b


def top_k(s, k):
    k = min(k, len(s))
    idx = np.argpartition(-s, k - 1)[:k]
    return idx[np.argsort(-s[idx], kind="stable")]


def z(x):
    return (x - x.mean()) / (x.std() + 1e-12)


def bm25_scores(ds):
    """Full BM25 score matrix rows are too big for FiQA; return list of top-100 candidates + the full scorer."""
    return bm25_index(ds)


def multi_zfuse_ndcg(ds, score_fns, weights_grid, depth=100):
    """score_fns: list of callables qi -> full score vector. weights_grid: (W, m) array.
    Returns (nq, W) nDCG@10 matrix of z-fusion over union of top-depth candidates."""
    W = np.asarray(weights_grid, dtype=np.float64)
    out = np.zeros((len(ds.qids), len(W)))
    for qi in range(len(ds.qids)):
        S = [f(qi) for f in score_fns]
        cand = np.unique(np.concatenate([top_k(s, depth) for s in S]))
        Z = np.stack([z(s[cand].astype(np.float64)) for s in S])  # m x c
        F = W @ Z  # W x c
        top = np.argsort(-F, axis=1, kind="stable")[:, :10]
        rel = ds.rel[qi]
        if not rel or ds.idcg[qi] == 0:
            continue
        g = np.vectorize(lambda d: rel.get(int(d), 0))(cand[top]) if len(rel) else 0
        disc = 1 / np.log2(np.arange(2, 12))
        out[qi] = (g * disc).sum(1) / ds.idcg[qi]
    return out


def cv_select(N, folds=5, seed=0):
    """N: (nq, W) per-query metric for each config. Returns (oof mean, config chosen on full train, its train mean)."""
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(N))
    parts = np.array_split(idx, folds)
    oof = np.zeros(len(N))
    for p in parts:
        tr = np.setdiff1d(idx, p)
        j = int(N[tr].mean(0).argmax())
        oof[p] = N[p, j]
    j = int(N.mean(0).argmax())
    return float(oof.mean()), j, float(N[:, j].mean())


def simplex(m, step=0.05):
    n = int(round(1 / step))
    if m == 2:
        return np.array([[i / n, 1 - i / n] for i in range(n + 1)])
    if m == 3:
        return np.array([[i / n, j / n, (n - i - j) / n] for i in range(n + 1) for j in range(n + 1 - i)])
    raise ValueError
