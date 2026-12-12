"""Experiment runner: every router on every dataset, lambda sweep, stats,
learning curves, cross-domain transfer and feature ablation.

Owners: Madi Mussabekov (integration), Azat Abutalifov (statistics/tables).
All outputs go to results/ as CSV and PNG.
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .bandits import BanditRouter
from .config import ACTIONS, DATASETS, DEFAULT_LAMBDA, FIGURES, LAMBDA_GRID, RESULTS, SEED
from .data import load_dataset
from .evaluation import (build_oracle_table, evaluate_choices, paired_bootstrap, per_query,
                         wilcoxon_p)
from .features import FeatureExtractor
from .qlearning import QRouter
from .retrieval import Retriever
from .routers import FixedRouter, OracleRouter, RandomRouter
from .routers.classifier import ClassifierRouter, RewardRegressionRouter
from .routers.llm_router import LLMRouter
from .routers.rules import RuleRouter


class Env:
    """Everything one dataset needs: retriever, oracle tables, features."""

    def __init__(self, name: str, groups=("surface", "qtype", "idf", "embed")):
        self.name = name
        self.ds = load_dataset(name)
        self.retriever = Retriever(self.ds)
        self.train, self.Vtr = build_oracle_table(self.ds, self.retriever, "train")
        self.test, self.Vte = build_oracle_table(self.ds, self.retriever, "test")
        self.set_features(groups)

    def set_features(self, groups):
        self.fx = FeatureExtractor(self.retriever.bm25, groups).fit(list(self.train["query"]), self.Vtr)
        self.Xtr = self.fx.transform(list(self.train["query"]), self.Vtr)
        self.Xte = self.fx.transform(list(self.test["query"]), self.Vte)
        # BM25-first variant: same features plus the confidence of the BM25 list.
        self.fx_pr = FeatureExtractor(self.retriever.bm25, (*groups, "bm25conf")).fit(list(self.train["query"]), self.Vtr)
        self.Xtr_pr = self.fx_pr.transform(list(self.train["query"]), self.Vtr)
        self.Xte_pr = self.fx_pr.transform(list(self.test["query"]), self.Vte)


def decision_overhead(router, choices: np.ndarray, table: pd.DataFrame) -> np.ndarray:
    """Per-question routing cost in ms.

    A router that reads the query embedding must call the embedder before it
    decides. If it then picks dense/hybrid the vector is reused (no extra
    cost); if it picks BM25 the embedding was paid for nothing.
    """
    over = np.full(len(table), router.overhead_ms())
    if isinstance(router, LLMRouter):
        over = router.per_query_overhead()
    if getattr(router, "uses_embedding", False):
        over = over + np.where(choices == ACTIONS.index("bm25"), table["t_embed"].to_numpy(), 0.0)
    if getattr(router, "bm25_first", False):
        # BM25 already ran to compute its confidence: free if the router keeps BM25
        # or picks hybrid (which reuses it), wasted if it switches to dense.
        over = over + np.where(choices == ACTIONS.index("dense"), table["t_bm25"].to_numpy(), 0.0)
    return over


class _PostRetrieval:
    """Wrap a router so it reads the BM25-first feature matrix (Xtr_pr / Xte_pr)."""

    bm25_first = True

    def __init__(self, inner, name):
        self.inner, self.name = inner, name
        self.uses_embedding = inner.uses_embedding

    def fit(self, X, table, lam):
        self.inner.fit(X, table, lam)
        return self

    def choose(self, X, texts):
        return self.inner.choose(X, texts)

    def overhead_ms(self):
        return self.inner.overhead_ms()

    def explain(self, x, text):
        return self.inner.explain(x, text)


def post_retrieval_routers(env: Env, lam: float, seed: int = SEED):
    """BM25-first routers: they run BM25 (about 0.5 ms), read its confidence, then decide."""
    return [_PostRetrieval(RewardRegressionRouter(), "bm25-first regression").fit(env.Xtr_pr, env.train, lam),
            _PostRetrieval(BanditRouter("linucb", alpha=0.5, seed=seed), "bm25-first linucb").fit(env.Xtr_pr, env.train, lam)]


def make_routers(env: Env, lam: float, seed: int = SEED, with_llm: bool = True):
    r = [FixedRouter(a) for a in ACTIONS]
    r += [RandomRouter(seed), RuleRouter(env.retriever.bm25),
          ClassifierRouter().fit(env.Xtr, env.train, lam),
          RewardRegressionRouter().fit(env.Xtr, env.train, lam),
          BanditRouter("eps-greedy", eps=0.1, seed=seed).fit(env.Xtr, env.train, lam),
          BanditRouter("lin-eps-greedy", eps=0.1, seed=seed).fit(env.Xtr, env.train, lam),
          BanditRouter("linucb", alpha=0.5, seed=seed).fit(env.Xtr, env.train, lam)]
    r += post_retrieval_routers(env, lam, seed)
    if with_llm:
        r.append(LLMRouter(cache_name=env.name))
    r.append(OracleRouter(env.test, lam))
    return r


def run_routers(env: Env, lam: float, seed: int = SEED, with_llm: bool = True):
    """Return (summary rows, per-question arrays) for all routers + Q-learning."""
    rows, perq = [], {}
    texts = list(env.test["query"])
    for router in make_routers(env, lam, seed, with_llm):
        ch = router.choose(env.Xte_pr if getattr(router, "bm25_first", False) else env.Xte, texts)
        over = decision_overhead(router, ch, env.test)
        m = evaluate_choices(env.test, ch, lam, over)
        rows.append({"dataset": env.name, "lambda": lam, "router": router.name, **m,
                     "overhead_ms": float(np.mean(over))})
        perq[router.name] = per_query(env.test, ch, lam, over)
    q = QRouter(lam, seed=seed).fit(env.train)
    m, nd, lat, _ = q.evaluate(env.test)
    rows.append({"dataset": env.name, "lambda": lam, "router": "q-learning (MDP)", **m, "overhead_ms": 0.0})
    perq["q-learning (MDP)"] = {"ndcg": nd, "lat": lat, "reward": nd - lam * lat / 100}
    return rows, perq


LEARNED = ["rules", "classifier", "reward-regression", "bm25-first regression", "bm25-first linucb", "eps-greedy", "lin-eps-greedy", "linucb", "llm-zero-shot", "q-learning (MDP)"]
FIXED = ["always-bm25", "always-dense", "always-hybrid"]


def significance(summary: pd.DataFrame, perq: dict, name: str, lam: float) -> list[dict]:
    """Best learned router vs best fixed retriever on reward and on nDCG@10."""
    s = summary.set_index("router")
    best_fixed = s.loc[FIXED, "reward"].idxmax()
    learned = [r for r in LEARNED if r in s.index]
    best_router = s.loc[learned, "reward"].idxmax()
    out = []
    for metric in ("reward", "ndcg", "lat"):
        a, b = perq[best_router][metric], perq[best_fixed][metric]
        mean, lo, hi = paired_bootstrap(a, b)
        out.append({"dataset": name, "lambda": lam, "router": best_router, "baseline": best_fixed,
                    "metric": metric, "diff": mean, "ci_low": lo, "ci_high": hi, "wilcoxon_p": wilcoxon_p(a, b)})
    # Also always compare against hybrid, the industry default.
    for r in learned:
        a, b = perq[r]["reward"], perq["always-hybrid"]["reward"]
        mean, lo, hi = paired_bootstrap(a, b)
        out.append({"dataset": name, "lambda": lam, "router": r, "baseline": "always-hybrid",
                    "metric": "reward", "diff": mean, "ci_low": lo, "ci_high": hi, "wilcoxon_p": wilcoxon_p(a, b)})
    return out


# --------------------------------------------------------------- figures
def plot_tradeoff(df: pd.DataFrame, name: str):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for router, g in df[df.dataset == name].groupby("router"):
        if router in FIXED or router == "random":
            r = g.iloc[0]
            ax.scatter(r.lat_mean, r.ndcg, marker="s", s=60, label=router, zorder=3)
        else:
            g = g.sort_values("lambda")
            ax.plot(g.lat_mean, g.ndcg, marker="o", ms=4, label=router)
    ax.set_xlabel("mean latency per question, ms (incl. routing cost)")
    ax.set_ylabel("nDCG@10")
    ax.set_title(f"{name}: quality vs latency across lambda")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(FIGURES / f"tradeoff_{name}.png", dpi=150)
    plt.close(fig)


def plot_regret(env: Env, lam: float, seeds=(0, 1, 2, 3, 4)):
    fig, ax = plt.subplots(figsize=(6.5, 4))
    rows = []
    for kind, kw in (("eps-greedy", {"eps": 0.1}), ("lin-eps-greedy", {"eps": 0.1}), ("linucb", {"alpha": 0.5})):
        curves = np.vstack([BanditRouter(kind, seed=s, epochs=3, **kw).fit(env.Xtr, env.train, lam).history["regret"]
                            for s in seeds])
        m, sd = curves.mean(0), curves.std(0)
        x = np.arange(1, len(m) + 1)
        ax.plot(x, m, label=kind)
        ax.fill_between(x, m - sd, m + sd, alpha=0.2)
        rows.append({"dataset": env.name, "lambda": lam, "agent": kind, "final_regret": m[-1], "steps": len(m)})
    ax.set_xlabel("questions seen (3 passes over train)")
    ax.set_ylabel("cumulative regret vs oracle")
    ax.set_title(f"{env.name}: bandit learning curves (lambda={lam}, 5 seeds)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / f"regret_{env.name}.png", dpi=150)
    plt.close(fig)
    return rows


# ------------------------------------------------------------ experiments
def main_experiment(datasets=DATASETS, lambdas=LAMBDA_GRID, with_llm: bool = True):
    all_rows, sig_rows, regret_rows, envs = [], [], [], {}
    for name in datasets:
        env = envs[name] = Env(name)
        for lam in lambdas:
            rows, perq = run_routers(env, lam, with_llm=with_llm)
            all_rows += rows
            sig_rows += significance(pd.DataFrame(rows), perq, name, lam)
            if lam == DEFAULT_LAMBDA:
                pd.DataFrame({k: v["ndcg"] for k, v in perq.items()}).assign(qid=env.test.qid.values) \
                    .to_csv(RESULTS / f"per_query_ndcg_{name}.csv", index=False)
        regret_rows += plot_regret(env, DEFAULT_LAMBDA)
    df = pd.DataFrame(all_rows)
    df.to_csv(RESULTS / "main_results.csv", index=False)
    pd.DataFrame(sig_rows).to_csv(RESULTS / "significance.csv", index=False)
    pd.DataFrame(regret_rows).to_csv(RESULTS / "regret.csv", index=False)
    for name in datasets:
        plot_tradeoff(df, name)
    return envs, df


def fixed_retriever_table(envs: dict[str, Env]) -> pd.DataFrame:
    """Our BM25 / dense / hybrid numbers, to check against published BEIR."""
    rows = []
    for name, env in envs.items():
        for a in ACTIONS:
            rows.append({"dataset": name, "action": a,
                         "ndcg10": env.test[f"{a}_ndcg"].mean(), "recall5": env.test[f"{a}_recall"].mean(),
                         "mrr10": env.test[f"{a}_mrr"].mean(), "lat_mean_ms": env.test[f"{a}_ms"].mean(),
                         "lat_p95_ms": env.test[f"{a}_ms"].quantile(0.95)})
        best = env.test[[f"{a}_ndcg" for a in ACTIONS]].to_numpy()
        rows.append({"dataset": name, "action": "oracle (max over actions)", "ndcg10": best.max(1).mean()})
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "fixed_retrievers.csv", index=False)
    return df


def cross_domain(envs: dict[str, Env], lam: float = DEFAULT_LAMBDA) -> pd.DataFrame:
    """Train a router on one dataset's train split, test on another's test split.

    Features use only the surface/qtype/idf groups (computed with the TARGET
    index) so the feature space is shared; embeddings differ per corpus.
    """
    groups = ("surface", "qtype", "idf")
    rows = []
    for src in envs:
        es = envs[src]
        fs = FeatureExtractor(es.retriever.bm25, groups).fit(list(es.train["query"]), es.Vtr)
        Xs = fs.transform(list(es.train["query"]), es.Vtr)
        routers = [ClassifierRouter(uses_embedding=False).fit(Xs, es.train, lam),
                   BanditRouter("linucb", uses_embedding=False, alpha=0.5).fit(Xs, es.train, lam)]
        for tgt in envs:
            et = envs[tgt]
            ft = FeatureExtractor(et.retriever.bm25, groups)
            ft.scaler = fs.scaler  # source scaling, target index statistics
            Xt = ft.transform(list(et.test["query"]), et.Vte)
            for r in routers:
                ch = r.choose(Xt, list(et.test["query"]))
                m = evaluate_choices(et.test, ch, lam, decision_overhead(r, ch, et.test))
                rows.append({"router": r.name, "train_on": src, "test_on": tgt, **m})
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "cross_domain.csv", index=False)
    return df


def ablation(envs: dict[str, Env], lam: float = DEFAULT_LAMBDA) -> pd.DataFrame:
    """Drop one feature group at a time (classifier and LinUCB)."""
    full = ("surface", "qtype", "idf", "embed")
    rows = []
    for name, env in envs.items():
        for drop in (None, *full):
            groups = tuple(g for g in full if g != drop)
            env.set_features(groups)
            for r in (ClassifierRouter(uses_embedding="embed" in groups).fit(env.Xtr, env.train, lam),
                      BanditRouter("linucb", uses_embedding="embed" in groups, alpha=0.5).fit(env.Xtr, env.train, lam)):
                ch = r.choose(env.Xte, list(env.test["query"]))
                m = evaluate_choices(env.test, ch, lam, decision_overhead(r, ch, env.test))
                rows.append({"dataset": name, "router": r.name, "dropped": drop or "(none)", **m})
        env.set_features(full)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "ablation.csv", index=False)
    return df


def by_question_type(envs: dict[str, Env], lam: float = DEFAULT_LAMBDA) -> pd.DataFrame:
    """Which action wins for which question type (has identifier, question word)."""
    from .features import question_type, surface_features

    rows = []
    for name, env in envs.items():
        t = env.test.copy()
        t["ident"] = [bool(surface_features(q)["has_ident"]) for q in t["query"]]
        t["qtype"] = [question_type(q) for q in t["query"]]
        for key in ("ident", "qtype"):
            for val, g in t.groupby(key):
                rows.append({"dataset": name, "group_by": key, "value": val, "n": len(g),
                             **{f"{a}_ndcg": g[f"{a}_ndcg"].mean() for a in ACTIONS},
                             "best": ACTIONS[int(np.argmax([g[f"{a}_ndcg"].mean() for a in ACTIONS]))]})
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "by_question_type.csv", index=False)
    return df


def bandit_seeds(envs: dict[str, Env], lam: float = DEFAULT_LAMBDA, seeds=range(10)) -> pd.DataFrame:
    """Bandit test results are seed-dependent: report mean and std over seeds."""
    rows = []
    for name, env in envs.items():
        for kind, kw in (("eps-greedy", {"eps": 0.1}), ("lin-eps-greedy", {"eps": 0.1}), ("linucb", {"alpha": 0.5})):
            vals = []
            for s in seeds:
                r = BanditRouter(kind, seed=s, **kw).fit(env.Xtr, env.train, lam)
                ch = r.choose(env.Xte, list(env.test["query"]))
                vals.append(evaluate_choices(env.test, ch, lam, decision_overhead(r, ch, env.test)))
            v = pd.DataFrame(vals)
            rows.append({"dataset": name, "agent": kind, "n_seeds": len(vals),
                         **{f"{k}_mean": v[k].mean() for k in ("ndcg", "reward", "lat_mean")},
                         **{f"{k}_std": v[k].std() for k in ("ndcg", "reward")}})
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "bandit_seeds.csv", index=False)
    return df


def label_ties(envs: dict[str, Env], lam: float = DEFAULT_LAMBDA) -> pd.DataFrame:
    """How often all three actions tie on nDCG (then the oracle label is just 'fastest')."""
    from .evaluation import oracle_actions, quality_matrix

    rows = []
    for name, env in envs.items():
        for split, t in (("train", env.train), ("test", env.test)):
            Q = quality_matrix(t)
            y = oracle_actions(t, lam)
            rows.append({"dataset": name, "split": split, "n": len(t),
                         "all_tie": float((np.ptp(Q, axis=1) == 0).mean()),
                         "all_zero": float((Q.max(axis=1) == 0).mean()),
                         **{f"label_{a}": float((y == i).mean()) for i, a in enumerate(ACTIONS)}})
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "label_ties.csv", index=False)
    return df


def run_all(datasets=DATASETS, with_llm: bool = True):
    envs, df = main_experiment(datasets, with_llm=with_llm)
    bandit_seeds(envs)
    label_ties(envs)
    fixed_retriever_table(envs)
    cross_domain(envs)
    ablation(envs)
    by_question_type(envs)
    # A small human-readable headline table at the default lambda.
    head = df[df["lambda"] == DEFAULT_LAMBDA][["dataset", "router", "ndcg", "recall5", "mrr", "lat_mean",
                                               "lat_p95", "reward", "oracle_agree", "share_bm25",
                                               "share_dense", "share_hybrid"]]
    head.round(4).to_csv(RESULTS / "headline.csv", index=False)
    (RESULTS / "run_info.json").write_text(json.dumps({"lambda_default": DEFAULT_LAMBDA,
                                                       "lambdas": list(LAMBDA_GRID),
                                                       "datasets": list(datasets), "seed": SEED}, indent=2))
    return envs
