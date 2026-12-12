"""Command-line entry point:  arr <command> [options]   (or  python -m arr ...)

Owner: Madi Mussabekov (integration).

  arr prepare                 download check, domain corpus, domain questions
  arr oracle  -d scifact      build the oracle table for one dataset
  arr experiment [--no-llm]   full experiment suite -> results/
  arr run -d fiqa -r linucb --lam 0.1 --alpha 1.0
                              one router with custom parameters vs baselines
  arr ask "How do I pretty-print JSON?" -d pydocs -r linucb --answer
                              route one question live, show sources and answer
  arr reliability             NIST AI RMF checks -> results/reliability.md
  arr demo                    start the Streamlit demo
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .config import ACTIONS, DATASETS, DEFAULT_LAMBDA, RAW, SEED

ROUTERS = ["rules", "classifier", "reward-regression", "eps-greedy", "lin-eps-greedy", "linucb",
           "bm25-first", "bm25-first-linucb", "llm", "q-learning", "cascade"]


def build_router(name: str, env, lam: float, args):
    from .bandits import BanditRouter
    from .experiments import _PostRetrieval
    from .routers.classifier import ClassifierRouter, RewardRegressionRouter
    from .routers.llm_router import LLMRouter
    from .routers.rules import RuleRouter

    if name == "rules":
        return RuleRouter(env.retriever.bm25)
    if name == "classifier":
        return ClassifierRouter(C=args.C).fit(env.Xtr, env.train, lam)
    if name in ("eps-greedy", "lin-eps-greedy"):
        return BanditRouter(name, eps=args.eps, seed=args.seed, epochs=args.epochs).fit(env.Xtr, env.train, lam)
    if name == "linucb":
        return BanditRouter("linucb", alpha=args.alpha, seed=args.seed, epochs=args.epochs).fit(env.Xtr, env.train, lam)
    if name == "reward-regression":
        return RewardRegressionRouter().fit(env.Xtr, env.train, lam)
    if name == "bm25-first":
        return _PostRetrieval(RewardRegressionRouter(), "bm25-first regression").fit(env.Xtr_pr, env.train, lam)
    if name == "bm25-first-linucb":
        bandit = BanditRouter("linucb", alpha=args.alpha, seed=args.seed, epochs=args.epochs)
        return _PostRetrieval(bandit, "bm25-first linucb").fit(env.Xtr_pr, env.train, lam)
    if name == "llm":
        return LLMRouter(cache_name=env.name)
    raise ValueError(name)


def cmd_prepare(args):
    from .data import build_domain_corpus, generate_domain_questions

    import io
    import zipfile

    import requests

    sources = {
        "scifact": ("https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip", RAW),
        "fiqa": ("https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/fiqa.zip", RAW),
        "pydocs": ("https://docs.python.org/3/archives/python-3.15-docs-text.zip", RAW / "pydocs"),
    }
    for name, (url, dest) in sources.items():
        if (RAW / name).exists():
            continue
        print(f"downloading {name} ...")
        r = requests.get(url, timeout=600)
        r.raise_for_status()
        zipfile.ZipFile(io.BytesIO(r.content)).extractall(dest)
    build_domain_corpus()
    if args.questions:
        generate_domain_questions(args.questions)


def cmd_oracle(args):
    from .data import load_dataset
    from .evaluation import build_oracle_table
    from .retrieval import Retriever

    ds = load_dataset(args.dataset)
    r = Retriever(ds)
    for split in ("train", "test"):
        t, _ = build_oracle_table(ds, r, split)
        print(split, len(t), "questions;", {a: round(t[f"{a}_ndcg"].mean(), 4) for a in ACTIONS})


def cmd_experiment(args):
    from .experiments import run_all

    run_all(tuple(args.datasets), with_llm=not args.no_llm)
    print(pd.read_csv("results/headline.csv").to_string(index=False))


def cmd_fusion(args):
    from .fusion import run_all

    main = run_all(tuple(args.datasets))
    print(main.round(4).to_string(index=False))


def cmd_deploy(args):
    from .deploy import run_all

    df = run_all(tuple(args.datasets))
    print(df.round(4).to_string(index=False))


def cmd_run(args):
    """Evaluate one router with user-chosen parameters next to the fixed baselines."""
    from .evaluation import evaluate_choices
    from .experiments import Env, decision_overhead
    from .qlearning import QRouter
    from .routers import FixedRouter, OracleRouter

    env = Env(args.dataset)
    lam = args.lam
    rows = []
    for r in [FixedRouter(a) for a in ACTIONS] + [OracleRouter(env.test, lam)]:
        ch = r.choose(env.Xte, list(env.test["query"]))
        rows.append({"router": r.name, **evaluate_choices(env.test, ch, lam, decision_overhead(r, ch, env.test))})
    if args.router == "cascade":
        from .fusion import evaluate

        rows += [r for r in evaluate(env, lam)[0] if r["method"] in ("z-fusion", "cascade")]
        for r in rows[-2:]:
            r["router"] = r.pop("method")
    elif args.router == "q-learning":
        q = QRouter(lam, alpha=args.q_alpha, eps=args.eps, epochs=args.epochs * 10, seed=args.seed).fit(env.train)
        m, *_ = q.evaluate(env.test)
        rows.append({"router": "q-learning (MDP)", **m})
        print(q.policy_table().to_string(index=False))
    else:
        r = build_router(args.router, env, lam, args)
        ch = r.choose(env.Xte_pr if getattr(r, "bm25_first", False) else env.Xte, list(env.test["query"]))
        rows.append({"router": r.name, **evaluate_choices(env.test, ch, lam, decision_overhead(r, ch, env.test))})
    cols = ["router", "ndcg", "recall5", "mrr", "lat_mean", "lat_p95", "reward", "oracle_agree",
            "share_bm25", "share_dense", "share_hybrid"]
    df = pd.DataFrame(rows)
    print(f"\n{args.dataset} test split, lambda={lam}\n")
    print(df[[c for c in cols if c in df]].round(4).to_string(index=False))


def cmd_ask(args):
    from .experiments import Env
    from .retrieval import generate_answer, passages

    env = Env(args.dataset)
    from . import llm

    if args.router == "cascade":
        return _ask_cascade(env, args)
    r = build_router(args.router, env, args.lam, args)
    llm.embed(["warm-up"])  # load the embedding model so the timing below is fair
    qvec, ms = llm.embed_query(args.question)
    x = (env.fx_pr if getattr(r, "bm25_first", False) else env.fx).one(args.question, qvec)
    a = int(r.choose(x[None, :], [args.question])[0])
    print(f"\nQuestion : {args.question}\nRouter   : {r.name} (lambda={args.lam})")
    print(f"Action   : {ACTIONS[a]}\nWhy      : {r.explain(x, args.question)}")
    res = env.retriever.search(ACTIONS[a], args.question, qvec=qvec)
    print(f"Latency  : {res.latency_ms:.1f} ms (+{ms:.1f} ms query embedding)\n\nTop sources:")
    for rank, i in enumerate(res.ranking[:5], 1):
        print(f"  {rank}. [{env.ds.doc_ids[i]}] {env.ds.titles[i][:70]} :: {env.ds.texts[i][:90]!r}")
    if args.answer:
        print("\nAnswer:\n" + generate_answer(args.question, passages(env.ds, res.ranking, 3)))


def _ask_cascade(env, args):
    """BM25 first; stop if BM25 looks confident, else embed and use tuned z-fusion (params from train)."""
    import time

    from . import llm
    from .fusion import b_peak, choose_params
    from .retrieval import generate_answer, passages

    alpha, tau = choose_params(env, args.lam)
    llm.embed(["warm-up"]); llm.embed_query("warm-up")
    t0 = time.perf_counter()
    sb = env.retriever.bm25.scores(args.question)
    peak = b_peak(sb)
    t_b = (time.perf_counter() - t0) * 1000
    print(f"\nQuestion : {args.question}\nRouter   : cascade (alpha={alpha}, tau={tau:.3f}, lambda={args.lam})")
    if peak > tau:
        ranking, lat = list(np.argsort(-sb)[:10]), t_b
        print(f"Action   : bm25 (stop)\nWhy      : BM25 peak {peak:.3f} > tau {tau:.3f}: one document stands out")
    else:
        qvec, te = llm.embed_query(args.question)
        t0 = time.perf_counter()
        sd = env.retriever.dense.scores(qvec)
        td = (time.perf_counter() - t0) * 1000
        order, _, tf = env.retriever.zfuse(sb, sd, alpha)
        ranking, lat = order.tolist(), t_b + te + td + tf
        print(f"Action   : z-fusion\nWhy      : BM25 peak {peak:.3f} <= tau {tau:.3f}: not confident, so embed and fuse")
    print(f"Latency  : {lat:.1f} ms\n\nTop sources:")
    for rank, i in enumerate(ranking[:5], 1):
        print(f"  {rank}. [{env.ds.doc_ids[i]}] {env.ds.titles[i][:70]} :: {env.ds.texts[i][:90]!r}")
    if args.answer:
        print("\nAnswer:\n" + generate_answer(args.question, passages(env.ds, ranking, 3)))


def cmd_reliability(args):
    from .bandits import BanditRouter
    from .experiments import Env
    from .reliability import run

    envs = {d: Env(d) for d in args.datasets}
    print(run(envs, lambda e: BanditRouter("linucb", alpha=0.5).fit(e.Xtr, e.train, DEFAULT_LAMBDA), args.n))


def cmd_demo(args):
    app = Path(__file__).resolve().parents[2] / "app" / "streamlit_app.py"
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(app)], check=False)


def main(argv=None):
    p = argparse.ArgumentParser(prog="arr", description="Adaptive Retrieval Routing for RAG")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("prepare"); s.add_argument("--questions", type=int, default=0)
    s.set_defaults(fn=cmd_prepare)
    s = sub.add_parser("oracle"); s.add_argument("-d", "--dataset", choices=DATASETS, required=True)
    s.set_defaults(fn=cmd_oracle)
    s = sub.add_parser("experiment"); s.add_argument("--datasets", nargs="+", default=list(DATASETS))
    s.add_argument("--no-llm", action="store_true"); s.set_defaults(fn=cmd_experiment)
    s = sub.add_parser("fusion", help="tuned z-fusion and BM25-first cascade (params from train)")
    s.add_argument("--datasets", nargs="+", default=list(DATASETS)); s.set_defaults(fn=cmd_fusion)
    s = sub.add_parser("deploy", help="final system on in-process embedders (needs pip install -e .[fast])")
    s.add_argument("--datasets", nargs="+", default=list(DATASETS)); s.set_defaults(fn=cmd_deploy)

    for name, fn in (("run", cmd_run), ("ask", cmd_ask)):
        s = sub.add_parser(name)
        if name == "ask":
            s.add_argument("question")
            s.add_argument("--answer", action="store_true", help="also generate an answer with the LLM")
        s.add_argument("-d", "--dataset", choices=DATASETS, default="pydocs")
        s.add_argument("-r", "--router", choices=ROUTERS, default="linucb")
        s.add_argument("--lam", type=float, default=DEFAULT_LAMBDA, help="price of time per 100 ms")
        s.add_argument("--alpha", type=float, default=0.5, help="LinUCB exploration bonus")
        s.add_argument("--eps", type=float, default=0.1, help="epsilon for eps-greedy / Q-learning")
        s.add_argument("--q-alpha", type=float, default=0.1, help="Q-learning step size")
        s.add_argument("--C", type=float, default=1.0, help="classifier inverse regularisation")
        s.add_argument("--epochs", type=int, default=1, help="passes over the train stream")
        s.add_argument("--seed", type=int, default=SEED)
        s.set_defaults(fn=fn)

    s = sub.add_parser("reliability"); s.add_argument("--datasets", nargs="+", default=list(DATASETS))
    s.add_argument("-n", type=int, default=20, help="answers to grade per dataset"); s.set_defaults(fn=cmd_reliability)
    s = sub.add_parser("demo"); s.set_defaults(fn=cmd_demo)

    args = p.parse_args(argv)
    np.set_printoptions(precision=4, suppress=True)
    args.fn(args)


if __name__ == "__main__":
    main()
