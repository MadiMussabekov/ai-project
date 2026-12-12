"""Tuned score fusion and a BM25-first cascade.

Owner: Madi Mussabekov (integration); the fusion function itself is in retrieval.py.

Two ideas, both chosen on the TRAIN split only and then scored once on test:

1. z-fusion. Mix z-normalised BM25 and dense scores with one weight alpha per
   dataset (Bruch et al., TOIS 2024), instead of rank fusion (RRF k=60).
   alpha is the grid value with the best mean train nDCG@10.
2. Cascade (Arabzadeh et al., CIKM 2021, simplified). Run BM25 first (<1 ms).
   If its top-1 score stands far above the top-10 mean (b_peak > tau), stop
   and return BM25. Otherwise embed the query and return z-fusion, reusing
   the BM25 scores. tau is the threshold with the best train reward.

Run: python -m arr fusion   -> results/fusion*.csv, figures/cascade_curve.png
"""
from __future__ import annotations

import json
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import CACHE, DATASETS, DEFAULT_LAMBDA, FIGURES, LAMBDA_GRID, RESULTS
from .evaluation import paired_bootstrap, score_ranking, wilcoxon_p
from .retrieval import top_k

ALPHAS = np.round(np.arange(0, 1.0001, 0.05), 2)


def b_peak(s_bm25: np.ndarray) -> float:
    """How far BM25's top-1 stands above its top-10 mean (0 = flat list, 1 = one clear hit)."""
    top = s_bm25[top_k(s_bm25, 10)]
    return float((top[0] - top.mean()) / (top[0] + 1e-9))


def fusion_runs(env, split: str) -> dict[str, np.ndarray]:
    """Per question: nDCG@10 of z-fusion for every alpha, fusion time, b_peak and its time. Cached."""
    table, V = (env.train, env.Vtr) if split == "train" else (env.test, env.Vte)
    path = CACHE / f"fusion_{env.name}_{split}.npz"
    if path.exists():
        z = np.load(path, allow_pickle=True)
        keep = np.isin(z["qid"], table["qid"].to_numpy())
        out = {k: z[k][keep] for k in z.files}
        if list(out["qid"]) == list(table["qid"]):
            return out
    ds, ret = env.ds, env.retriever
    n = len(table)
    N, T = np.zeros((n, len(ALPHAS))), np.zeros((n, len(ALPHAS)))
    peak, tpeak = np.zeros(n), np.zeros(n)
    for i, (qid, q) in enumerate(zip(table["qid"], table["query"])):
        sb, sd = ret.bm25.scores(q), ret.dense.scores(V[i])
        t0 = time.perf_counter()
        peak[i] = b_peak(sb)
        tpeak[i] = (time.perf_counter() - t0) * 1000
        for j, a in enumerate(ALPHAS):
            order, _, T[i, j] = ret.zfuse(sb, sd, a)
            N[i, j] = score_ranking(ds, order.tolist(), ds.qrels[split][qid])["ndcg"]
    out = {"qid": table["qid"].to_numpy(), "ndcg": N, "fuse_ms": T, "peak": peak, "peak_ms": tpeak}
    np.savez(path, **out)
    return out


def _stop_reward(t, f, j, lam, tau):
    """Per-question (reward, ndcg, latency) of the cascade with threshold tau (stop if peak > tau)."""
    stop = f["peak"] > tau
    lat_b = t["t_bm25"].to_numpy() + f["peak_ms"]
    lat_z = lat_b + t["t_embed"].to_numpy() + t["t_dense"].to_numpy() + f["fuse_ms"][:, j]
    nd = np.where(stop, t["bm25_ndcg"].to_numpy(), f["ndcg"][:, j])
    lat = np.where(stop, lat_b, lat_z)
    return nd - lam * lat / 100, nd, lat, stop


def choose_params(env, lam: float = DEFAULT_LAMBDA) -> tuple[float, float]:
    """alpha and tau from the train split only."""
    f = fusion_runs(env, "train")
    j = int(f["ndcg"].mean(0).argmax())
    cands = np.unique(np.quantile(f["peak"], np.linspace(0.3, 1.0, 36)))
    cands = np.append(cands, np.inf)  # inf = never stop
    vals = [_stop_reward(env.train, f, j, lam, tau)[0].mean() for tau in cands]
    return float(ALPHAS[j]), float(cands[int(np.argmax(vals))])


def evaluate(env, lam: float = DEFAULT_LAMBDA):
    """Score the fixed actions, z-fusion and the cascade on test; return rows, per-question arrays, params."""
    alpha, tau = choose_params(env, lam)
    j = int(np.where(ALPHAS == alpha)[0][0])
    t, f = env.test, fusion_runs(env, "test")
    perq = {}
    for a in ("bm25", "dense", "hybrid"):
        nd, lat = t[f"{a}_ndcg"].to_numpy(), t[f"{a}_ms"].to_numpy()
        perq[f"always-{a}"] = {"ndcg": nd, "lat": lat, "reward": nd - lam * lat / 100}
    r, nd, lat, _ = _stop_reward(t, f, j, lam, np.inf)
    perq["z-fusion"] = {"ndcg": nd, "lat": lat, "reward": r}
    r, nd, lat, stop = _stop_reward(t, f, j, lam, tau)
    perq["cascade"] = {"ndcg": nd, "lat": lat, "reward": r}
    rows = [{"dataset": env.name, "lambda": lam, "method": k, "ndcg": v["ndcg"].mean(), "lat_mean": v["lat"].mean(),
             "lat_p95": np.percentile(v["lat"], 95), "reward": v["reward"].mean(),
             "alpha": alpha if k in ("z-fusion", "cascade") else np.nan,
             "tau": tau if k == "cascade" else np.nan, "stop_share": stop.mean() if k == "cascade" else np.nan}
            for k, v in perq.items()]
    return rows, perq, alpha, tau


def significance(name, lam, perq):
    fixed = ["always-bm25", "always-dense", "always-hybrid"]
    best = max(fixed, key=lambda k: perq[k]["reward"].mean())
    pairs = [("z-fusion", "always-hybrid"), ("z-fusion", best), ("cascade", best), ("cascade", "z-fusion")]
    out = []
    for a, b in dict.fromkeys(pairs):
        for m in ("reward", "ndcg", "lat"):
            mean, lo, hi = paired_bootstrap(perq[a][m], perq[b][m])
            out.append({"dataset": name, "lambda": lam, "method": a, "baseline": b, "metric": m,
                        "diff": mean, "ci_low": lo, "ci_high": hi, "wilcoxon_p": wilcoxon_p(perq[a][m], perq[b][m])})
    return out


def cascade_curve(env):
    """For each lambda: tau chosen on train, cascade scored on test, and random stopping at the same share."""
    rows = []
    for lam in LAMBDA_GRID:
        alpha, tau = choose_params(env, lam)
        j = int(np.where(ALPHAS == alpha)[0][0])
        f = fusion_runs(env, "test")
        _, nd, lat, stop = _stop_reward(env.test, f, j, lam, tau)
        s = stop.mean()
        nd_rand = s * env.test["bm25_ndcg"].mean() + (1 - s) * f["ndcg"][:, j].mean()  # expected value
        rows.append({"dataset": env.name, "lambda": lam, "tau": tau, "stop_share": s, "ndcg": nd.mean(),
                     "lat_mean": lat.mean(), "ndcg_random_same_share": nd_rand})
    return rows


def plot_curve(curve: pd.DataFrame, main: pd.DataFrame):
    fig, axes = plt.subplots(1, len(curve.dataset.unique()), figsize=(10, 3.4))
    for ax, (d, g) in zip(np.atleast_1d(axes), curve.groupby("dataset", sort=False)):
        g = g.sort_values("stop_share")
        ax.plot(g.lat_mean, g.ndcg, "o-", color="#2E5E8E", label="cascade (tau from train)", ms=5, lw=2)
        ax.plot(g.lat_mean, g.ndcg_random_same_share, "s--", color="#9AA0A6", label="random stop, same share", ms=4)
        m = main[(main.dataset == d)].set_index("method")
        for k, c in (("always-bm25", "#555"), ("always-dense", "#C1631F"), ("always-hybrid", "#1E2430")):
            ax.plot(m.loc[k, "lat_mean"], m.loc[k, "ndcg"], "D", color=c, ms=6)
            ax.annotate(k.replace("always-", ""), (m.loc[k, "lat_mean"], m.loc[k, "ndcg"]), fontsize=7,
                        xytext=(4, -10), textcoords="offset points")
        ax.set_title({"scifact": "SciFact", "fiqa": "FiQA-2018", "pydocs": "Python docs (domain)"}.get(d, d))
        ax.set_xlabel("mean latency, ms")
        ax.grid(alpha=0.25)
    np.atleast_1d(axes)[0].set_ylabel("nDCG@10 (test)")
    np.atleast_1d(axes)[0].legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGURES / "cascade_curve.png", dpi=200)
    plt.close(fig)


def run_all(datasets=DATASETS):
    from .experiments import Env

    rows, sig, curve, params = [], [], [], {}
    for name in datasets:
        env = Env(name)
        r, perq, alpha, tau = evaluate(env)
        rows += r
        sig += significance(name, DEFAULT_LAMBDA, perq)
        curve += cascade_curve(env)
        params[name] = {"alpha": alpha, "tau": tau}
        print(f"{name}: alpha={alpha} tau={tau:.3f}")
    main = pd.DataFrame(rows)
    main.to_csv(RESULTS / "fusion.csv", index=False)
    pd.DataFrame(sig).to_csv(RESULTS / "fusion_significance.csv", index=False)
    curve = pd.DataFrame(curve)
    curve.to_csv(RESULTS / "cascade_curve.csv", index=False)
    (RESULTS / "fusion_params.json").write_text(json.dumps(params, indent=1))
    plot_curve(curve, main)
    return main
