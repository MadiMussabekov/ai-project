"""Deployment options for the final system (z-fusion + BM25-first cascade).

Owner: Madi Mussabekov.

The router experiments use nomic-embed-text through Ollama. Here the final
system is rebuilt on other embedders run in-process (sentence-transformers on
the GPU, fp16), which removes about 10 ms of HTTP overhead per query:

  granite-30m  ibm-granite/granite-embedding-30m-english   tiny and fast, no prefixes
  mxbai-large  mixedbread-ai/mxbai-embed-large-v1           larger, stronger on BEIR

For every option and dataset, alpha (fusion weight) and tau (cascade threshold)
are chosen on TRAIN; test is scored once. Query-embedding time is measured per
test question, one query at a time, after a warm-up.

Needs the optional extra: pip install -e .[fast]   (torch with CUDA + sentence-transformers)
Run: python -m arr deploy   -> results/deploy*.csv, figures/deploy_pareto.png
"""
from __future__ import annotations

import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import CACHE, DATASETS, DEFAULT_LAMBDA, FIGURES, RESULTS
from .evaluation import paired_bootstrap, score_ranking, wilcoxon_p
from .fusion import ALPHAS, b_peak

MODELS = {
    "granite-30m": ("ibm-granite/granite-embedding-30m-english", "", ""),
    "mxbai-large": ("mixedbread-ai/mxbai-embed-large-v1", "Represent this sentence for searching relevant passages: ", ""),
}
_loaded: dict = {}


def encoder(tag: str):
    """Load a sentence-transformers model once: fp16 on CUDA, else Apple MPS, else CPU (slow)."""
    if tag not in _loaded:
        import torch
        from sentence_transformers import SentenceTransformer

        hf = MODELS[tag][0]
        if torch.cuda.is_available():
            dev, kw = "cuda", {"torch_dtype": torch.float16}
        elif torch.backends.mps.is_available():
            dev, kw = "mps", {}
        else:
            dev, kw = "cpu", {}
        m = SentenceTransformer(hf, device=dev, model_kwargs=kw)
        m.max_seq_length = 512
        _loaded[tag] = m
    return _loaded[tag]


def _enc(m, texts, bs=64):
    return m.encode(texts, batch_size=bs, normalize_embeddings=True, convert_to_numpy=True,
                    show_progress_bar=False).astype(np.float32)


def doc_vectors(tag: str, ds) -> np.ndarray:
    path = CACHE / f"{ds.name}_ip_{tag}_docs.npy"
    if path.exists():
        return np.load(path)
    m, (_, _, dp) = encoder(tag), MODELS[tag]
    D = _enc(m, [dp + ds.doc_text(i)[:2000] for i in range(len(ds.doc_ids))], 32)
    np.save(path, D)
    return D


def query_vectors(tag: str, queries: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Embed one query at a time, as in deployment; return vectors and ms per query."""
    m, qp = encoder(tag), MODELS[tag][1]
    for q in queries[:10]:  # warm-up
        _enc(m, [qp + q], 1)
    V, T = [], []
    for q in queries:
        t0 = time.perf_counter()
        V.append(_enc(m, [qp + q], 1)[0])
        T.append((time.perf_counter() - t0) * 1000)
    return np.vstack(V), np.asarray(T)


def runs(env, tag: str, split: str) -> dict[str, np.ndarray]:
    """Per question: z-fusion nDCG for every alpha, and all stage timings. Cached."""
    table = env.train if split == "train" else env.test
    path = CACHE / f"deploy_{env.name}_{tag}_{split}.npz"
    if path.exists():
        z = np.load(path, allow_pickle=True)
        keep = np.isin(z["qid"], table["qid"].to_numpy())
        out = {k: z[k][keep] for k in z.files}
        if list(out["qid"]) == list(table["qid"]):
            return out
    ds, ret = env.ds, env.retriever
    D = doc_vectors(tag, ds)
    Q, t_embed = query_vectors(tag, list(table["query"]))
    n = len(table)
    N, Tf = np.zeros((n, len(ALPHAS))), np.zeros((n, len(ALPHAS)))
    nd_dense, t_dense, peak, t_peak = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    for i, (qid, q) in enumerate(zip(table["qid"], table["query"])):
        rel = ds.qrels[split][qid]
        sb = ret.bm25.scores(q)
        t0 = time.perf_counter()
        peak[i] = b_peak(sb)
        t_peak[i] = (time.perf_counter() - t0) * 1000
        t0 = time.perf_counter()
        sd = D @ Q[i]
        t_dense[i] = (time.perf_counter() - t0) * 1000
        nd_dense[i] = score_ranking(ds, np.argsort(-sd)[:10].tolist(), rel)["ndcg"]
        for j, a in enumerate(ALPHAS):
            order, _, Tf[i, j] = ret.zfuse(sb, sd, a)
            N[i, j] = score_ranking(ds, order.tolist(), rel)["ndcg"]
    out = {"qid": table["qid"].to_numpy().astype(str), "ndcg": N, "fuse_ms": Tf, "dense_ndcg": nd_dense, "t_embed": t_embed,
           "t_dense": t_dense, "peak": peak, "peak_ms": t_peak}
    np.savez(path, **out)
    return out


def _cascade(table, r, j, lam, tau):
    stop = r["peak"] > tau
    lat_b = table["t_bm25"].to_numpy() + r["peak_ms"]
    lat_z = lat_b + r["t_embed"] + r["t_dense"] + r["fuse_ms"][:, j]
    nd = np.where(stop, table["bm25_ndcg"].to_numpy(), r["ndcg"][:, j])
    lat = np.where(stop, lat_b, lat_z)
    return {"ndcg": nd, "lat": lat, "reward": nd - lam * lat / 100}, stop.mean()


def choose(env, tag, lam=DEFAULT_LAMBDA):
    r = runs(env, tag, "train")
    j = int(r["ndcg"].mean(0).argmax())
    cands = np.append(np.unique(np.quantile(r["peak"], np.linspace(0.3, 1.0, 36))), np.inf)
    tau = cands[int(np.argmax([_cascade(env.train, r, j, lam, t)[0]["reward"].mean() for t in cands]))]
    return j, float(tau)


def evaluate(env, lam=DEFAULT_LAMBDA):
    from .fusion import evaluate as nomic_eval

    rows, perq = [], {}
    rows_n, base, a_n, tau_n = nomic_eval(env, lam)
    share_n = next(r["stop_share"] for r in rows_n if r["method"] == "cascade")
    for k in ("always-bm25", "always-dense", "always-hybrid", "z-fusion", "cascade"):
        perq[k if k.startswith("always") else f"{k}: nomic (Ollama)"] = base[k]
    meta = {"z-fusion: nomic (Ollama)": (a_n, np.nan, np.nan), "cascade: nomic (Ollama)": (a_n, tau_n, share_n)}
    t = env.test
    for tag in MODELS:
        j, tau = choose(env, tag, lam)
        r = runs(env, tag, "test")
        lat_d = r["t_embed"] + r["t_dense"]
        perq[f"dense: {tag}"] = {"ndcg": r["dense_ndcg"], "lat": lat_d, "reward": r["dense_ndcg"] - lam * lat_d / 100}
        perq[f"z-fusion: {tag}"], _ = _cascade(t, r, j, lam, np.inf)
        perq[f"cascade: {tag}"], share = _cascade(t, r, j, lam, tau)
        meta[f"z-fusion: {tag}"] = (ALPHAS[j], np.nan, np.nan)
        meta[f"cascade: {tag}"] = (ALPHAS[j], tau, share)
    for k, v in perq.items():
        a, tau, share = meta.get(k, (np.nan, np.nan, np.nan))
        rows.append({"dataset": env.name, "lambda": lam, "system": k, "ndcg": v["ndcg"].mean(),
                     "lat_mean": v["lat"].mean(), "lat_p95": np.percentile(v["lat"], 95), "reward": v["reward"].mean(),
                     "alpha": a, "tau": tau, "stop_share": share})
    return rows, perq


def significance(name, lam, perq):
    fixed = ["always-bm25", "always-dense", "always-hybrid"]
    best = max(fixed, key=lambda k: perq[k]["reward"].mean())
    out = []
    for k in perq:
        if k in fixed:
            continue
        for b in dict.fromkeys([best, "always-hybrid", "cascade: nomic (Ollama)"]):
            if b == k:
                continue
            for m in ("reward", "ndcg", "lat"):
                mean, lo, hi = paired_bootstrap(perq[k][m], perq[b][m])
                out.append({"dataset": name, "lambda": lam, "system": k, "baseline": b, "metric": m, "diff": mean,
                            "ci_low": lo, "ci_high": hi, "wilcoxon_p": wilcoxon_p(perq[k][m], perq[b][m])})
    return out


def plot(df: pd.DataFrame):
    names = {"scifact": "SciFact", "fiqa": "FiQA-2018", "pydocs": "Python docs (domain)"}
    style = {"nomic (Ollama)": ("#9AA0A6", "o"), "granite-30m": ("#2E5E8E", "o"), "mxbai-large": ("#C1631F", "o")}
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.5))
    for ax, (d, g) in zip(axes, df.groupby("dataset", sort=False)):
        for _, r in g.iterrows():
            if r.system.startswith("always"):
                ax.plot(r.lat_mean, r.ndcg, "D", color="#1E2430", ms=5)
                ax.annotate(r.system.replace("always-", ""), (r.lat_mean, r.ndcg), fontsize=7, xytext=(4, -9),
                            textcoords="offset points")
        for emb, (c, mk) in style.items():
            s = g[g.system.str.endswith(emb) & ~g.system.str.startswith("dense")]
            s = s.sort_values("lat_mean")
            ax.plot(s.lat_mean, s.ndcg, "-", color=c, lw=1.5)
            for _, r in s.iterrows():
                ax.plot(r.lat_mean, r.ndcg, "s" if r.system.startswith("cascade") else "o", color=c, ms=6,
                        label=f"{emb}" if r.system.startswith("z-fusion") else None)
        ax.set_title(names.get(d, d))
        ax.set_xlabel("mean latency per question, ms")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("nDCG@10 (test)")
    axes[1].legend(fontsize=7, loc="lower center", title="embedder (● z-fusion, ■ cascade)", title_fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGURES / "deploy_pareto.png", dpi=200)
    plt.close(fig)


def run_all(datasets=DATASETS, lam=DEFAULT_LAMBDA):
    from .experiments import Env

    rows, sig = [], []
    for name in datasets:
        env = Env(name)
        r, perq = evaluate(env, lam)
        rows += r
        sig += significance(name, lam, perq)
        print(f"{name} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "deploy.csv", index=False)
    pd.DataFrame(sig).to_csv(RESULTS / "deploy_significance.csv", index=False)
    plot(df)
    return df
