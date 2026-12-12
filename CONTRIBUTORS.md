# Who owns what

Each member owns their files, commits them from their own GitHub account, and
must be able to explain and change them at the defense. The instructor asks
each of us two open questions and may ask to re-run code with new parameters.

| Member | Role | Files | Tests |
|---|---|---|---|
| Madi Mussabekov | Team lead; bandits, BM25-first routers, Q-learning, features, integration | `src/arr/bandits.py`, `src/arr/qlearning.py`, `src/arr/features.py`, `src/arr/config.py`, `src/arr/cli.py`, `src/arr/experiments.py` (integration part), `src/arr/fusion.py`, `src/arr/deploy.py`, `src/arr/routers/__init__.py` | `tests/test_bandits.py`, `tests/test_features.py` |
| Azat Amen | Datasets, domain corpus, question labelling | `src/arr/data.py`, `data/processed/pydocs/spot_check.csv` (manual check) | `tests/test_data.py` |
| Altair Kabdrakhmanov | Retrieval backends, answer generation | `src/arr/retrieval.py`, `src/arr/llm.py` | `tests/test_retrieval.py` |
| Azat Abutalifov | Evaluation harness, oracle table, statistics | `src/arr/evaluation.py`, `experiments.py`: `significance`, `fixed_retriever_table`, `by_question_type` | `tests/test_evaluation.py` |
| Aslanbek Assylbekov | Rule-based and classifier routers | `src/arr/routers/rules.py`, `src/arr/routers/classifier.py` | `tests/test_routers.py` |
| Shyngys Utzhanov | LLM router, Streamlit demo, reliability | `src/arr/routers/llm_router.py`, `app/streamlit_app.py`, `src/arr/reliability.py` | `tests/test_llm_router.py` |

## Own change: one small task per member, done by you, committed by you

Each task takes 1–3 hours, and you must be able to explain it. Run `run.bat test` before you commit.

| Member | Task | How to check |
|---|---|---|
| Madi | Add a `ThompsonSampling` agent to `bandits.py` (Bayesian linear regression per action; sample θ, pick the argmax) and register it in `make_agent` | `run.bat run -d pydocs -r thompson` next to LinUCB |
| Azat Amen | Review `data/processed/pydocs/spot_check.csv`: 18 questions are already marked `ok=0` with a reason. Check about 30 more by hand, then run `apply_spot_check()` and note how many you removed | Fewer test questions in `run.bat run -d pydocs` |
| Altair | Add a `--rrf-k` option (default 60) and try k = 10 / 60 / 200 on the **train** split; keep the best | Hybrid nDCG in `results/fixed_retrievers.csv` |
| Azat Abutalifov | Add a Holm–Bonferroni correction to `significance.csv` (we compare many routers to hybrid at once) | A new `p_holm` column |
| Aslanbek | Add rule R5 (for example, a yes/no question → hybrid) and choose its threshold on the train split only | `run.bat run -d fiqa -r rules` |
| Shyngys | Give the LLM router 3 few-shot examples in its prompt and compare oracle agreement with the zero-shot version (delete the cache file `data/cache/llm_router_*.json` first) | The `oracle_agree` column |

## Before the defense, each member

1. Reads their files line by line and runs their test: `run.bat test`.
2. Can answer: what does my module take in, what does it return, which
   design choice did we make and why, and what is its weakest point.
3. Can re-run their part with new parameters (see README, "Run with your own parameters").
