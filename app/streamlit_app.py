"""Streamlit demo: type a question, see which retriever the agent picks and why.

Owner: Shyngys Utzhanov.
Run:  arr demo    (or  streamlit run app/streamlit_app.py)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from arr import llm
from arr.bandits import BanditRouter
from arr.config import ACTIONS, DATASETS, DEFAULT_LAMBDA, FIGURES, RESULTS
from arr.evaluation import score_ranking
from arr.experiments import Env
from arr.retrieval import generate_answer, passages
from arr.routers.classifier import ClassifierRouter
from arr.routers.llm_router import LLMRouter
from arr.routers.rules import RuleRouter

st.set_page_config(page_title="Adaptive Retrieval Routing", layout="wide")


@st.cache_resource(show_spinner="Loading indexes and oracle tables...")
def get_env(name: str) -> Env:
    llm.embed(["warm-up"])  # load the embedding model once
    return Env(name)


@st.cache_resource(show_spinner="Training router...")
def get_router(dataset: str, kind: str, lam: float, alpha: float):
    env = get_env(dataset)
    if kind == "rules":
        return RuleRouter(env.retriever.bm25)
    if kind == "classifier":
        return ClassifierRouter().fit(env.Xtr, env.train, lam)
    if kind == "llm":
        return LLMRouter(cache_name=dataset)
    return BanditRouter(kind, alpha=alpha, eps=0.1).fit(env.Xtr, env.train, lam)


EXAMPLES = {
    "pydocs": ["How do I make json.dumps sort the keys?",
               "How can I run several tasks at the same time and wait for all of them?",
               "What does shutil.copytree do when the destination exists?"],
    "scifact": ["0-dimensional biomaterials lack inductive properties.",
                "Vitamin D deficiency is associated with higher risk of tuberculosis."],
    "fiqa": ["Is it better to pay off my mortgage early or invest?", "What is a 401k rollover?"],
}

st.title("Adaptive Retrieval Routing for RAG")
st.caption("An agent picks BM25, dense or hybrid retrieval per question, trading nDCG@10 against latency.")

with st.sidebar:
    dataset = st.selectbox("Corpus", DATASETS, index=DATASETS.index("pydocs"))
    kind = st.selectbox("Router", ["linucb", "lin-eps-greedy", "classifier", "rules", "llm"])
    lam = st.slider("lambda (price of 100 ms)", 0.0, 0.5, DEFAULT_LAMBDA, 0.01)
    alpha = st.slider("LinUCB alpha", 0.0, 2.0, 0.5, 0.1)
    want_answer = st.checkbox("Generate answer with llama3.1", value=True)
    compare = st.checkbox("Also run all three actions (compare)", value=True)
    if not llm.is_up():
        st.error("Ollama is not running: start it first.")

env = get_env(dataset)
router = get_router(dataset, kind, lam, alpha)

tab_ask, tab_results = st.tabs(["Ask", "Results"])

with tab_ask:
    pick = st.selectbox("Example or test question", ["(type your own)"] + EXAMPLES.get(dataset, [])
                        + list(env.test["query"].head(30)))
    question = st.text_input("Question", value="" if pick == "(type your own)" else pick)
    if question:
        qvec, embed_ms = llm.embed_query(question)
        x = env.fx.one(question, qvec)
        a = int(router.choose(x[None, :], [question])[0])
        c1, c2, c3 = st.columns(3)
        c1.metric("Chosen action", ACTIONS[a].upper())
        res = env.retriever.search(ACTIONS[a], question, qvec=qvec)
        c2.metric("Retrieval latency", f"{res.latency_ms:.1f} ms")
        c3.metric("Query embedding", f"{embed_ms:.1f} ms")
        st.info(f"**Why:** {router.explain(x, question)}")

        # If the question is from the test split we know the gold documents.
        row = env.test[env.test["query"] == question]
        rel = env.ds.qrels["test"].get(row["qid"].iloc[0], {}) if len(row) else {}

        if compare:
            comp = []
            for b in ACTIONS:
                r = env.retriever.search(b, question, qvec=qvec)
                m = score_ranking(env.ds, r.ranking, rel) if rel else {}
                comp.append({"action": b, "latency_ms": round(r.latency_ms, 1),
                             "nDCG@10": round(m["ndcg"], 3) if m else None, "chosen": "<-" if b == ACTIONS[a] else ""})
            st.dataframe(pd.DataFrame(comp), hide_index=True)

        st.subheader("Sources")
        for rank, i in enumerate(res.ranking[:5], 1):
            gold = " (gold)" if env.ds.doc_ids[i] in rel else ""
            with st.expander(f"{rank}. {env.ds.titles[i][:90] or env.ds.doc_ids[i]}{gold}"):
                st.write(env.ds.texts[i][:1500])
        if want_answer:
            with st.spinner("Generating answer..."):
                st.subheader("Answer")
                st.write(generate_answer(question, passages(env.ds, res.ranking, 3)))

with tab_results:
    p = RESULTS / "headline.csv"
    if p.exists():
        df = pd.read_csv(p)
        st.dataframe(df[df.dataset == dataset], hide_index=True)
    for f in (f"tradeoff_{dataset}.png", f"regret_{dataset}.png"):
        if (FIGURES / f).exists():
            st.image(str(FIGURES / f))
