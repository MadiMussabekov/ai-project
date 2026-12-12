# Who owns what

Each member owns their files, commits them from their own GitHub account, and
must be able to explain and change them at the defense. The instructor asks
each of us two open questions and may ask to re-run code with new parameters.

| Member | Role | Files | Tests |
|---|---|---|---|
| Madi Mussabekov | Team lead; bandits, Q-learning, features, integration | `src/arr/bandits.py`, `src/arr/qlearning.py`, `src/arr/features.py`, `src/arr/config.py`, `src/arr/cli.py`, `src/arr/experiments.py` (integration part), `src/arr/routers/__init__.py` | `tests/test_bandits.py` |
| Azat Amen | Datasets, domain corpus, question labelling | `src/arr/data.py`, `data/processed/pydocs/spot_check.csv` (manual check) | `tests/test_data.py` |
| Altair Kabdrakhmanov | Retrieval backends, answer generation | `src/arr/retrieval.py`, `src/arr/llm.py` | `tests/test_retrieval.py` |
| Azat Abutalifov | Evaluation harness, oracle table, statistics | `src/arr/evaluation.py`, `experiments.py`: `significance`, `fixed_retriever_table`, `by_question_type` | `tests/test_evaluation.py` |
| Aslanbek Assylbekov | Rule-based and classifier routers | `src/arr/routers/rules.py`, `src/arr/routers/classifier.py` | `tests/test_routers.py` |
| Shyngys Utzhanov | LLM router, Streamlit demo, reliability | `src/arr/routers/llm_router.py`, `app/streamlit_app.py`, `src/arr/reliability.py` | `tests/test_llm_router.py` |

## Before the defense, each member

1. Reads their files line by line and runs their test: `run.bat test`.
2. Can answer: what does my module take in, what does it return, which
   design choice did we make and why, and what is its weakest point.
3. Can re-run their part with new parameters (see README, "Run with your own parameters").
