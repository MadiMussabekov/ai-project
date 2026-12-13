"""Reliability and bias check, using the NIST AI RMF as a checklist.

Owner: Shyngys Utzhanov.

NIST AI RMF "Measure" function, applied to our router:
  1. Failure modes   - where does the router lose most against the oracle?
  2. Domain bias     - does a router trained on one corpus favour one action elsewhere?
  3. Latency tail    - p95 latency, not only the mean.
  4. Faithfulness    - are generated answers supported by the retrieved sources?
Writes results/reliability.md and CSVs.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import llm
from .config import ACTIONS, DEFAULT_LAMBDA, RESULTS, SEED
from .evaluation import oracle_actions, quality_matrix
from .features import question_type, surface_features
from .retrieval import generate_answer, passages

JUDGE_SYSTEM = (
    "You are a strict grader. Given numbered sources, a question and an answer, judge:\n"
    "faithful: every claim in the answer is supported by the sources (true/false).\n"
    "answers_question: the answer actually addresses the question (true/false).\n"
    'Return JSON: {"faithful": true|false, "answers_question": true|false}'
)


def failure_modes(env, router, lam: float = DEFAULT_LAMBDA) -> pd.DataFrame:
    """Per-question loss vs oracle, grouped by question type and identifier flag."""
    t = env.test
    ch = router.choose(env.Xte, list(t["query"]))
    Q = quality_matrix(t)
    best = oracle_actions(t, lam)
    idx = np.arange(len(t))
    df = pd.DataFrame({
        "qid": t["qid"], "query": t["query"], "chosen": [ACTIONS[c] for c in ch],
        "oracle": [ACTIONS[b] for b in best], "ndcg_loss": Q[idx, best] - Q[idx, ch],
        "qtype": [question_type(q) for q in t["query"]],
        "ident": [bool(surface_features(q)["has_ident"]) for q in t["query"]],
    })
    return df


def faithfulness(env, router, n: int = 20, seed: int = SEED) -> pd.DataFrame:
    """Generate answers from the router's chosen retrieval and grade them with an LLM judge."""
    rng = np.random.default_rng(seed)
    t = env.test
    pick = rng.choice(len(t), size=min(n, len(t)), replace=False)
    ch = router.choose(env.Xte[pick], list(t["query"].iloc[pick]))
    rows = []
    for i, a in zip(pick, ch):
        q = t["query"].iloc[i]
        res = env.retriever.search(ACTIONS[a], q, qvec=env.Vte[i])
        ps = passages(env.ds, res.ranking, k=3)
        ans = generate_answer(q, ps)
        ctx = "\n\n".join(f"[{j + 1}] {p[:1200]}" for j, p in enumerate(ps))
        g = llm.chat_json(f"Sources:\n{ctx}\n\nQuestion: {q}\n\nAnswer: {ans}", system=JUDGE_SYSTEM, max_tokens=40)
        rows.append({"dataset": env.name, "qid": t["qid"].iloc[i], "action": ACTIONS[a], "question": q,
                     "answer": ans, "faithful": bool(g.get("faithful", False)),
                     "answers_question": bool(g.get("answers_question", False)),
                     "ndcg": t[f"{ACTIONS[a]}_ndcg"].iloc[i]})
    return pd.DataFrame(rows)


def run(envs: dict, router_factory, n_answers: int = 20, lam: float = DEFAULT_LAMBDA) -> str:
    """Run all four checks; router_factory(env) returns a fitted router."""
    lines = ["# Reliability check (NIST AI RMF, Measure function)", "",
             f"Router: LinUCB, lambda = {lam}. Test splits only.", ""]
    fm_all, fa_all = [], []
    for name, env in envs.items():
        router = router_factory(env)
        fm = failure_modes(env, router, lam).assign(dataset=name)
        fm_all.append(fm)
        fa = faithfulness(env, router, n_answers)
        fa_all.append(fa)
    fm = pd.concat(fm_all)
    fa = pd.concat(fa_all)
    fm.to_csv(RESULTS / "reliability_failures.csv", index=False)
    fa.to_csv(RESULTS / "reliability_answers.csv", index=False)

    lines += ["## 1. Failure modes: mean nDCG@10 lost vs oracle", "",
              fm.groupby(["dataset", "qtype"])["ndcg_loss"].agg(["count", "mean"]).round(3).to_markdown(), "",
              fm.groupby(["dataset", "ident"])["ndcg_loss"].agg(["count", "mean"]).round(3).to_markdown(), "",
              "Worst 5 questions:", "",
              fm.sort_values("ndcg_loss", ascending=False).head(5)[["dataset", "query", "chosen", "oracle", "ndcg_loss"]]
              .to_markdown(index=False), ""]
    cd = RESULTS / "cross_domain.csv"
    if cd.exists():
        c = pd.read_csv(cd)
        lines += ["## 2. Domain bias: action shares when trained on one corpus, tested on another", "",
                  c[["router", "train_on", "test_on", "ndcg", "share_bm25", "share_dense", "share_hybrid"]]
                  .round(3).to_markdown(index=False), ""]
    main = RESULTS / "main_results.csv"
    if main.exists():
        m = pd.read_csv(main)
        m = m[m["lambda"] == lam]
        lines += ["## 3. Latency tail (ms)", "",
                  m[["dataset", "router", "lat_mean", "lat_p95"]].round(1).to_markdown(index=False), ""]
    lines += ["## 4. Answer faithfulness (LLM judge, llama3.1:8b)", "",
              fa.groupby("dataset")[["faithful", "answers_question"]].mean().round(2).to_markdown(), "",
              "Caveat: the judge is the same model family as the generator, so it is lenient; "
              "treat these numbers as an upper bound.", ""]
    text = "\n".join(lines)
    (RESULTS / "reliability.md").write_text(text, encoding="utf-8")
    return text
