# Final defense: script and Q&A prep

Deck: `docs/Defense_Adaptive_Retrieval_Routing.pptx` (22 slides, about 21 min plus the demo).
The full text for each slide is in its speaker notes. The instructor can interrupt at any time, asks
**two open questions per member** at the end (about 3 min each), and may ask us to **run the code with new parameters**.

## Running order

| # | Speaker | Slides | Time | Topic |
|---|---|---|---|---|
| 1 | Madi Mussabekov | 1–2 | 1:30 | Intro, team, agenda |
| 2 | Altair Kabdrakhmanov | 3–4 | 2:30 | Broader context, problem, claims |
| 3 | Aslanbek Assylbekov | 5, 7 | 2:30 | Literature review, the agent types |
| 4 | Madi Mussabekov | 6, 8 | 2:30 | System, oracle table, LinUCB, Q-learning |
| 5 | Azat Amen | 9 | 1:30 | Data, domain corpus, BEIR sanity check |
| 6 | Azat Abutalifov | 10–12 | 3:00 | Protocol, statistics, headline results |
| 7 | Shyngys Utzhanov | 13 | 1:15 | The LLM-router surprise |
| 8 | Madi Mussabekov | 14 | 1:30 | Critique: why learning did not help more |
| 9 | Azat Amen | 15 | 1:15 | What worked: identifiers, transfer |
| 10 | Madi Mussabekov | 16–18 | 3:00 | From critique to a better system: z-fusion, cascade, fast and quality modes |
| 11 | Shyngys Utzhanov | 19–20 | 3:00 | NIST reliability check, live demo |
| 12 | Madi Mussabekov | 21–22 | 1:00 | Conclusion, questions |

## Before the defense (checklist)

- [ ] Ollama running; `ollama list` shows `nomic-embed-text` and `llama3.1:8b`.
- [ ] `run.bat test` gives 25 passed.
- [ ] Open the demo once before the session (`run.bat demo`). The first load builds indexes, about 30 s.
- [ ] Warm up the LLM with one `run.bat ask ... --answer`, because the first call loads the model (several seconds).
- [ ] Every member has pushed their own files from their own GitHub account (see CONTRIBUTORS.md).
- [ ] Report `docs/MussabekovP1.pdf` (with the GitHub link filled in) submitted to Teams.

## Commands the instructor may ask for

```
run.bat run -d fiqa -r linucb --lam 0.1 --alpha 1.0 --seed 3     # any router, any lambda/alpha/seed
run.bat run -d scifact -r lin-eps-greedy --eps 0.3 --epochs 3
run.bat run -d pydocs -r classifier --C 0.1
run.bat run -d scifact -r bm25-first                             # BM25 first, then decide
run.bat run -d pydocs -r cascade --lam 0.2                       # our final system, params from train
run.bat deploy --datasets pydocs                                 # fast (granite) and quality (mxbai) modes, ~1 min
run.bat ask "json.dumps" -d pydocs -r cascade                    # confident BM25 -> stops in < 1 ms
run.bat run -d pydocs -r q-learning --lam 0.02 --q-alpha 0.2 --eps 0.3
run.bat run -d fiqa -r rules --lam 0
run.bat ask "your question" -d pydocs -r linucb --answer
```

Each takes 5–30 s (indexes load from cache). `--lam 0` means quality only, and a large lambda (0.5) pushes
every learner toward BM25. That is a good live check that the reward works.

## Likely questions, by owner (answer in 2–3 sentences, then offer to show the code)

### Madi: bandits, Q-learning, features, integration
- **Why is this a contextual bandit and not supervised learning?** We only see the reward of the action we take.
  The oracle table is used to *simulate* that partial feedback, and the bandit never reads the other arms' rewards.
- **What does LinUCB's bonus do, and what happens when alpha changes?** `α·√(xᵀA⁻¹x)` is large for contexts unlike past
  ones, so the agent explores there. With α = 0 it is greedy; with a large α it keeps exploring. Demo: `--alpha 0` vs `--alpha 2`.
- **Why Sherman–Morrison?** It updates A⁻¹ after a rank-1 change in O(d²) instead of inverting in O(d³). A unit test checks it against `np.linalg.inv`.
- **Why did LinUCB not beat hybrid?** The arms differ by 0.02–0.04 nDCG on average, a single question swings by about 0.4, and we
  have 141–1,000 training questions. Even a full-information linear model barely ties the best fixed arm, so the features carry little signal.
- **Define the MDP of the extension.** States: identifier flag, length flag, then a confidence bin and the first action. Actions: BM25, dense, hybrid,
  then stop, reformulate or escalate. Reward only at the end, γ = 1, with the Q-learning update rule.
- **Did you try letting the router look at the results first?** Yes, two ways. The Q-learning cascade sees a confidence bin after the first
  retrieval, and the BM25-first routers run BM25 (under 1 ms) and add four features about its score list (top-1, margin, peak). That changed
  reward by at most 0.004. BM25's confidence does not tell you whether dense would have done better.
- **Isn't z-fusion just a better hybrid, not a router?** Partly, yes, and we say so. It learns one weight per corpus
  instead of one per question, because our analysis showed the per-question version adds nothing. The cascade on top
  is the routing agent: a reflex rule whose threshold is learned. Both together beat the best fixed retriever on FiQA and Python docs.
- **Did you tune on the test set?** No. α and τ come from train; test was run once. On SciFact the train gain (+0.022)
  did not replicate (+0.001), and we report that instead of hiding it.
- **Why z-scores and not RRF?** RRF keeps only ranks. When BM25's top hit is far ahead of the rest, RRF forgets that;
  z-scores keep it. Bruch et al. (TOIS 2024) found the same on BEIR.
- **How do you know the cascade is not just cheap?** At the same share of stopped questions, random stopping loses
  0.012–0.013 nDCG on SciFact and Python docs (slide 17).
- **Why is in-process embedding so much faster?** Ollama's HTTP path costs about 10 ms per call whatever the model:
  granite-30m takes ~14 ms through Ollama and ~5 ms in-process. The vectors are the same model, so quality does not change.
- **Isn't mxbai's gain just memorised BEIR data?** Possibly in part, we say so. But our own Python-docs corpus is certainly
  unseen and shows +0.072 nDCG@10 over hybrid, CI [+0.042, +0.104].
- **Why not a cross-encoder reranker?** We tried three. Only bge-reranker-v2-m3 helps (+0.01 to +0.04 on train), and it costs
  100–500 ms per question, 7–35× the whole pipeline. At our price of time it does not pay.
- **Is the oracle table cheating?** It is used only to simulate feedback on *train* and as an upper bound. Every reported number is on the test split.

### Azat Amen: data
- **Why generate questions with an LLM instead of labelling by hand?** It is reproducible, gives twice as many questions, and keeps a gold passage
  by construction. The risks are false negatives and wording copied from the passage, which favours BM25. We report both.
- **Did anyone check the questions?** Yes. An LLM check flagged only 1 of 300, too lenient, so we read all 300 and removed 18 (vague, "this function",
  or the gold passage is not the obvious answer). Every removal has a reason in `spot_check.csv`. 282 remain, 141 train and 141 test.
- **How did you chunk the docs?** By section heading, about 180 words per passage, never crossing a heading. The heading goes into the title.
- **Why are only 1,000 FiQA train questions used?** To keep the oracle table cheap. It is a seeded random sample of 5,500.
- **What do the identifier vs non-identifier numbers show?** BM25 gets 0.874 with an identifier and 0.546 without, so the signal is strong, and that is why the rules win.

### Altair: retrieval
- **Explain BM25 and your parameters.** BM25 combines IDF with saturated term frequency normalised by document length. k1 = 0.9 and b = 0.4
  (the Anserini defaults). Our own sparse implementation precomputes per-term weights, so a query is a column sum.
- **What is RRF and why k = 60?** score = Σ 1/(k + rank). It is robust to different score scales; k = 60 is the value from Cormack et al. 2009.
- **Why is dense so much slower than BM25?** The search itself is a 0.4–5 ms matrix product. The query-embedding call to Ollama is 11–17 ms on average.
- **How is your BM25 different from BEIR's?** BEIR uses Elasticsearch. Ours is within 0.02 nDCG (0.684 vs 0.665 on SciFact, 0.244 vs 0.236 on FiQA).

### Azat Abutalifov: evaluation and statistics
- **Define nDCG@10.** DCG = Σ rel_i / log2(i+1) over the top 10, divided by the ideal DCG. Graded relevance, BEIR convention.
- **Why a paired bootstrap?** Both routers answer the same questions, so we resample the per-question *differences*. We report the 95% percentile CI of the mean difference.
- **The Wilcoxon p is tiny but the CI includes zero. Why?** Wilcoxon tests the median and is driven by many small, consistent latency savings. The bootstrap tests the mean,
  where quality differences are large but rare. We use the bootstrap CI as the primary test.
- **Reward regression's CI on Python docs excludes zero. Isn't that a win?** Barely: the lower bound is +0.000, Wilcoxon gives p = 0.39, and we
  compare about ten routers, so after a multiple-comparison correction it is not significant. We say so in the report.
- **How do you handle ties in the oracle label?** The faster action wins. That turned out to make most labels BM25 (critique slide 14).

### Aslanbek: rules and classifier
- **Walk through your rules.** R1 identifier → BM25. R2 short query with a rare term → BM25. R3 long how/why/what question → dense. R4 otherwise hybrid. The first rule that fires wins.
- **How is this Adaptive-RAG?** Same method: a small classifier on automatically collected labels. Their label is question complexity, ours is the best retriever.
- **Why does the classifier fail?** 40–58% of training questions are ties, and every tie gets the label BM25, so it learns "almost always BM25".
  Reward regression predicts the reward per action and avoids this: +0.04 to +0.09 reward over the classifier.
- **Could the rules overfit to our corpus?** Yes. They were written with the identifier hypothesis in mind, which suits Python docs. On SciFact they are behind hybrid.

### Shyngys: LLM router, demo, reliability
- **Why is the LLM router so slow, and how would you fix it?** One llama3.1-8B generation takes 410–480 ms. Options are a much smaller model,
  caching, or distilling its decisions into the classifier. But its decisions were not better than the cheap routers anyway.
- **What did the NIST AI RMF check find?** Failure modes on FiQA "how" questions, a BM25 bias in the classifier that survives transfer (73–100%),
  p95 latency under 28 ms, and faithfulness of 90/60/25% by an LLM judge.
- **Why is SciFact faithfulness only 25%?** SciFact queries are claims, not questions, so the generator often answers something else. The judge is also the same
  model family, which makes it lenient overall.
- **What happens if the LLM returns invalid JSON?** It falls back to hybrid. A unit test covers this.
