"""Summary figures for the report and slides (reads results/*.csv).

Owner: Azat Abutalifov.  Run:  python -m arr.report_figures
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import DEFAULT_LAMBDA, FIGURES, RESULTS

# Reference categorical palette (validated, light mode), fixed slot order.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GRAY, INK, INK2 = "#9c9c9c", "#191919", "#666666"
DS = ["scifact", "fiqa", "pydocs"]
NICE = {"scifact": "SciFact", "fiqa": "FiQA-2018", "pydocs": "Python docs (domain)"}

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": "#cccccc", "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlecolor": INK,
})


def fig_delta_vs_hybrid():
    """Reward difference vs always-hybrid with 95% bootstrap CI, one panel per dataset."""
    s = pd.read_csv(RESULTS / "significance.csv")
    s = s[(s["lambda"] == DEFAULT_LAMBDA) & (s["baseline"] == "always-hybrid") & (s["metric"] == "reward")]
    s = s.drop_duplicates(["dataset", "router"])
    order = ["rules", "classifier", "reward-regression", "bm25-first regression", "eps-greedy", "lin-eps-greedy", "linucb",
             "q-learning (MDP)", "llm-zero-shot"]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.7), sharey=True)
    for ax, d in zip(axes, DS):
        g = s[s.dataset == d].set_index("router").reindex(order)
        y = np.arange(len(order))[::-1]
        for yi, (r, row) in zip(y, g.iterrows()):
            if r == "llm-zero-shot":
                ax.annotate(f"llm: {row['diff']:+.2f} (off scale)", (-0.095, yi), fontsize=7, color=INK2, va="center")
                continue
            sig = row.ci_low > 1e-6 or row.ci_high < -1e-6
            c = BLUE if row["diff"] > 1e-6 else GRAY
            ax.plot([row.ci_low, row.ci_high], [yi, yi], color=c, lw=2, solid_capstyle="round")
            ax.plot(row["diff"], yi, "o", ms=6 if sig else 5, color=c,
                    mfc=c if sig else "white", mew=2)
        ax.axvline(0, color=INK, lw=1)
        ax.set_xlim(-0.1, 0.1)
        ax.set_title(NICE[d])
        ax.set_xlabel("reward vs always-hybrid (95% CI)")
        ax.grid(axis="x", alpha=0.25)
    axes[0].set_yticks(np.arange(len(order))[::-1], order)
    fig.text(0.01, 0.005, f"lambda = {DEFAULT_LAMBDA}. Filled dot = CI excludes 0. Right of the line = better than hybrid.",
             fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(FIGURES / "delta_vs_hybrid.png", dpi=200)
    plt.close(fig)


def fig_tradeoff():
    """nDCG@10 vs mean latency (log scale) at the default lambda."""
    h = pd.read_csv(RESULTS / "headline.csv")
    show = {"always-bm25": "BM25", "always-dense": "dense", "always-hybrid": "hybrid", "rules": "rules",
            "reward-regression": "reward-regr.", "linucb": "LinUCB", "q-learning (MDP)": "Q-learning",
            "llm-zero-shot": "LLM router", "oracle": "oracle"}
    kind = lambda r: GRAY if r.startswith("always") else (ORANGE if r == "oracle" else BLUE)
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4))
    for ax, d in zip(axes, DS):
        g = h[(h.dataset == d) & h.router.isin(show)]
        g = g.sort_values("ndcg")
        for j, (_, r) in enumerate(g.iterrows()):
            ax.scatter(max(r.lat_mean, 0.2), r.ndcg, s=42, color=kind(r.router), edgecolor="white", lw=2, zorder=3)
            # alternate label side so close points do not collide
            ax.annotate(show[r.router], (max(r.lat_mean, 0.2), r.ndcg), textcoords="offset points",
                        xytext=(6, -3) if j % 2 == 0 else (-6, -3), ha="left" if j % 2 == 0 else "right",
                        fontsize=7, color=INK2)
        ax.set_xscale("log")
        ax.set_title(NICE[d])
        ax.set_xlabel("mean latency, ms (log; incl. routing)")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("nDCG@10")
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, label=l)
               for c, l in ((GRAY, "fixed retriever"), (BLUE, "router"), (ORANGE, "oracle (upper bound)"))]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(FIGURES / "tradeoff_summary.png", dpi=200)
    plt.close(fig)


def fig_oracle_gap():
    """Best fixed retriever vs best router vs oracle, nDCG@10."""
    h = pd.read_csv(RESULTS / "headline.csv")
    rows = []
    for d in DS:
        g = h[h.dataset == d].set_index("router")
        fixed = g.loc[["always-bm25", "always-dense", "always-hybrid"], "ndcg"].max()
        routers = g.drop(["always-bm25", "always-dense", "always-hybrid", "oracle", "random"]).ndcg.max()
        rows.append((d, fixed, routers, g.loc["oracle", "ndcg"]))
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    x = np.arange(len(DS))
    w = 0.26
    for k, (lab, c) in enumerate((("best fixed retriever", GRAY), ("best router", BLUE), ("oracle", ORANGE))):
        vals = [r[k + 1] for r in rows]
        bars = ax.bar(x + (k - 1) * (w + 0.02), vals, w, color=c, label=lab)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", fontsize=7, color=INK2)
    ax.set_xticks(x, [NICE[d] for d in DS])
    ax.set_ylabel("nDCG@10")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.15))
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURES / "oracle_gap.png", dpi=200)
    plt.close(fig)


def fig_regret_vs_fixed(envs=None):
    """Cumulative reward of each bandit minus the best fixed action in hindsight (train stream)."""
    from .bandits import BanditRouter
    from .evaluation import reward_matrix
    from .experiments import Env

    envs = envs or {d: Env(d) for d in DS}
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2))
    for ax, d in zip(axes, DS):
        e = envs[d]
        R = reward_matrix(e.train, DEFAULT_LAMBDA)
        for (kind, kw), c in zip((("eps-greedy", {"eps": 0.1}), ("lin-eps-greedy", {"eps": 0.1}),
                                  ("linucb", {"alpha": 0.5})), (BLUE, ORANGE, AQUA)):
            curves = []
            for s in range(5):
                rng = np.random.default_rng(s)
                b = BanditRouter(kind, seed=s, epochs=3, **kw).fit(e.Xtr, e.train, DEFAULT_LAMBDA)
                # rebuild the replay order used inside fit to get the per-step best-fixed reward
                order = np.concatenate([rng.permutation(len(R)) for _ in range(3)])
                best_fixed = R[order, R.mean(0).argmax()]
                curves.append(np.cumsum(b.history["reward"] - best_fixed))
            m = np.mean(curves, 0)
            ax.plot(np.arange(1, len(m) + 1), m, color=c, lw=2, label=kind)
        ax.axhline(0, color=INK, lw=1)
        ax.set_title(NICE[d])
        ax.set_xlabel("questions seen (3 passes)")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("cum. reward vs best fixed")
    axes[0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGURES / "regret_vs_fixed.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    import sys

    fig_delta_vs_hybrid()
    fig_tradeoff()
    fig_oracle_gap()
    if "--fast" not in sys.argv:
        fig_regret_vs_fixed()
    print("figures written to", FIGURES)
