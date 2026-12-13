"""Evaluation harness: metrics, oracle table, rewards, statistical tests.

Owner: Azat Abutalifov.

The ORACLE TABLE is built once per dataset split: every question x every
action -> nDCG@10, Recall@5, MRR@10 and latency. Bandits replay it and
see only the reward of the action they chose, so all agents face the same
environment and experiments are cheap and repeatable.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats

from .config import ACTIONS, CACHE, TOP_K
from .data import Dataset


# ----------------------------------------------------------------- metrics
def ndcg_at_k(ranked_ids: list[str], rel: dict[str, int], k: int = TOP_K) -> float:
    """nDCG@k with graded relevance (BEIR convention: gain = rel)."""
    dcg = sum(rel.get(d, 0) / math.log2(i + 2) for i, d in enumerate(ranked_ids[:k]))
    ideal = sorted(rel.values(), reverse=True)[:k]
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def recall_at_k(ranked_ids: list[str], rel: dict[str, int], k: int = 5) -> float:
    if not rel:
        return 0.0
    return len(set(ranked_ids[:k]) & set(rel)) / len(rel)


def mrr_at_k(ranked_ids: list[str], rel: dict[str, int], k: int = TOP_K) -> float:
    for i, d in enumerate(ranked_ids[:k]):
        if d in rel:
            return 1.0 / (i + 1)
    return 0.0


def score_ranking(ds: Dataset, ranking: list[int], rel: dict[str, int]) -> dict[str, float]:
    ids = [ds.doc_ids[i] for i in ranking]
    return {"ndcg": ndcg_at_k(ids, rel), "recall": recall_at_k(ids, rel), "mrr": mrr_at_k(ids, rel)}


# ------------------------------------------------------------ oracle table
def build_oracle_table(ds: Dataset, retriever, split: str, warmup: int = 5) -> tuple[pd.DataFrame, np.ndarray]:
    """Run every action on every query of `split`.

    Returns (table, query vectors). Columns:
      qid, query, <a>_ndcg, <a>_recall, <a>_mrr, <a>_ms for a in ACTIONS,
      t_bm25, t_embed, t_dense, t_fuse (stage timings),
      bm25_top1, bm25_margin, dense_top1, dense_margin (confidence after step 1, for the MDP),
      bm25_prf_ndcg, bm25_prf_ms, dense_prf_ndcg, dense_prf_ms (reformulation actions, for the MDP).
    Cached in data/cache as CSV + NPY.
    """
    path = CACHE / f"oracle_{ds.name}_{split}.csv"
    vpath = CACHE / f"qvecs_{ds.name}_{split}.npy"
    if path.exists() and vpath.exists():
        table, vecs = pd.read_csv(path, dtype={"qid": str}), np.load(vpath)
        # Questions removed from the qrels after the table was built (e.g. by the
        # domain-question review) are dropped here, so the cache stays valid.
        keep = table["qid"].isin(set(ds.qrels[split])).to_numpy()
        return table[keep].reset_index(drop=True), vecs[keep]

    from tqdm import tqdm

    queries = ds.split_queries(split)
    for _, q in queries[:warmup]:  # warm caches / GPU so the first timings are fair
        retriever.run_all(q)
    rows, vecs = [], []
    for qid, q in tqdm(queries, desc=f"oracle {ds.name}/{split}"):
        rel = ds.qrels[split][qid]
        res = retriever.run_all(q)
        row = {"qid": qid, "query": q}
        for a in ACTIONS:
            m = score_ranking(ds, res[a].ranking, rel)
            row.update({f"{a}_{k}": v for k, v in m.items()})
            row[f"{a}_ms"] = res[a].latency_ms
        row.update({f"t_{k}": v for k, v in res["bm25"].parts.items()})
        for a in ("bm25", "dense"):
            s = res[a].scores
            row[f"{a}_top1"] = s[0]
            row[f"{a}_margin"] = (s[0] - s[1]) / (abs(s[0]) + 1e-9)
        qvec = retriever.last_qvec
        prf_b = retriever.prf_bm25(q, res["bm25"].ranking)
        prf_d = retriever.prf_dense(qvec, res["dense"].ranking)
        row["bm25_prf_ndcg"] = score_ranking(ds, prf_b.ranking, rel)["ndcg"]
        row["bm25_prf_ms"] = prf_b.latency_ms
        row["dense_prf_ndcg"] = score_ranking(ds, prf_d.ranking, rel)["ndcg"]
        row["dense_prf_ms"] = prf_d.latency_ms
        rows.append(row)
        vecs.append(qvec)
    table = pd.DataFrame(rows)
    table.to_csv(path, index=False)
    vecs = np.vstack(vecs)
    np.save(vpath, vecs)
    return table, vecs


# ------------------------------------------------------------------ reward
def latency_matrix(table: pd.DataFrame) -> np.ndarray:
    return table[[f"{a}_ms" for a in ACTIONS]].to_numpy()


def quality_matrix(table: pd.DataFrame, metric: str = "ndcg") -> np.ndarray:
    return table[[f"{a}_{metric}" for a in ACTIONS]].to_numpy()


def reward_matrix(table: pd.DataFrame, lam: float) -> np.ndarray:
    """r(q, a) = nDCG@10(q, a) - lam * latency_ms(q, a) / 100.

    lam is the price of time: lam = 0.05 means 100 ms cost 0.05 nDCG.
    """
    return quality_matrix(table) - lam * latency_matrix(table) / 100.0


def oracle_actions(table: pd.DataFrame, lam: float) -> np.ndarray:
    """Best action per question. Ties (e.g. all actions score 0) go to the
    faster action because latency is part of the reward; at lam = 0 ties go
    to the action with lower latency explicitly."""
    R = reward_matrix(table, lam) - 1e-9 * latency_matrix(table)
    return R.argmax(axis=1)


# -------------------------------------------------------------- evaluation
def evaluate_choices(table: pd.DataFrame, choices: np.ndarray, lam: float,
                     overhead_ms: np.ndarray | float = 0.0) -> dict[str, float]:
    """Score a router's per-question choices on a table.

    overhead_ms is the router's own decision cost per question, added to latency.
    """
    n = len(table)
    idx = np.arange(n)
    ndcg = quality_matrix(table, "ndcg")[idx, choices]
    lat = latency_matrix(table)[idx, choices] + overhead_ms
    out = {
        "ndcg": ndcg.mean(),
        "recall5": quality_matrix(table, "recall")[idx, choices].mean(),
        "mrr": quality_matrix(table, "mrr")[idx, choices].mean(),
        "lat_mean": lat.mean(),
        "lat_p95": np.percentile(lat, 95),
        "reward": (ndcg - lam * lat / 100).mean(),
        "oracle_agree": (choices == oracle_actions(table, lam)).mean(),
    }
    for i, a in enumerate(ACTIONS):
        out[f"share_{a}"] = (choices == i).mean()
    return out


def per_query(table: pd.DataFrame, choices: np.ndarray, lam: float, overhead_ms=0.0) -> dict[str, np.ndarray]:
    idx = np.arange(len(table))
    ndcg = quality_matrix(table)[idx, choices]
    lat = latency_matrix(table)[idx, choices] + overhead_ms
    return {"ndcg": ndcg, "lat": lat, "reward": ndcg - lam * lat / 100}


# ------------------------------------------------------------------- stats
def paired_bootstrap(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 0,
                     alpha: float = 0.05) -> tuple[float, float, float]:
    """Mean of (a - b) with a percentile bootstrap CI over questions."""
    rng = np.random.default_rng(seed)
    d = np.asarray(a) - np.asarray(b)
    boots = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    return float(d.mean()), float(np.percentile(boots, 100 * alpha / 2)), float(np.percentile(boots, 100 * (1 - alpha / 2)))


def wilcoxon_p(a: np.ndarray, b: np.ndarray) -> float:
    """Two-sided Wilcoxon signed-rank p-value; 1.0 if all differences are zero."""
    d = np.asarray(a) - np.asarray(b)
    if np.allclose(d, 0):
        return 1.0
    return float(stats.wilcoxon(a, b, zero_method="zsplit").pvalue)
