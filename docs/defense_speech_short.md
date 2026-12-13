# Short defense speech (8–9 minutes)

Simple words, about 130 words per minute. Six equal parts, one after another.
Slide numbers match `Defense_Adaptive_Retrieval_Routing.pptx`. Q&A prep is in `defense_script.md`.

| Speaker   | Slides | Topic                                    | Time  |
| --------- | ------ | ---------------------------------------- | ----- |
| Speaker 1 | 1–4    | Intro, problem, reward                   | ~1:25 |
| Speaker 2 | 5–8    | Related work, system, agents             | ~1:25 |
| Speaker 3 | 9–10   | Data, how we tested                      | ~1:25 |
| Speaker 4 | 11–13  | Results, LLM surprise                    | ~1:25 |
| Speaker 5 | 14–17  | Why it failed, what we built instead     | ~1:25 |
| Speaker 6 | 18–22  | Two modes, reliability, demo, conclusion | ~1:25 |

---

### Speaker 1 — slides 1–4

Good afternoon. Our project is "Adaptive Retrieval Routing for RAG".
RAG means that before a chatbot answers, it first searches a set of documents and gives the best pieces to the language model. If the search fails, the answer fails too.

There are three common ways to search. BM25 is keyword search. It is very fast and works best when the question contains an exact name, like `json.dumps`. Dense search turns text into numbers that capture meaning, so it finds the right page even when the words are different, but it is slower, 10 to 20 milliseconds. Hybrid runs both and merges the results. Most companies simply use hybrid for every question.

But no method wins everywhere. So our question is: can an AI agent learn which method to use for each question?
We score every choice with a reward: search quality minus a small penalty for time. Quality is nDCG@10, a number from 0 to 1 that shows how high the right documents appear in the top 10. The agent makes one choice per question and only sees the result of that choice. In AI terms, this is a contextual bandit problem.

### Speaker 2 — slides 5–8

Most related papers, like Self-RAG and Adaptive-RAG, decide whether to search at all, or how many times. Very few decide which search method to use, and almost nobody counts the time the router itself spends on deciding. That is the gap we fill.

Our system works like this. A question comes in, and we describe it with 27 numbers: its length, its type, how rare its words are, and so on. The router looks at these numbers and picks BM25, dense or hybrid. Then we search, and llama3.1 writes an answer with sources.

We compared all agent types from the course on the same task. Hand-written if-then rules and an LLM that picks the tool do not learn at all. A classifier and a reward predictor learn offline from examples. Bandits learn online by trying.

The main bandit is LinUCB. It predicts the reward of each action and adds a bonus that is big for questions that look new, so the agent explores there and the bonus shrinks as it learns. We also built Q-learning for a two-step version: first try cheap BM25, then decide to stop or call a stronger search.

### Speaker 3 — slides 9–10

We used three datasets. SciFact has scientific claims. FiQA has finance questions from online forums, with about 57 thousand posts. The third one we built ourselves: about 3,000 passages from the Python documentation.

For this dataset, llama3.1 wrote questions from a given passage. Half of the questions name an exact function, and half avoid names, so both search styles are tested. We then read all 300 questions by hand and removed 18 bad ones. We also checked that our basic search scores match the published numbers, so the setup is correct.

Now, how we tested. Each dataset is split into two parts. The agents learn on the first part and are scored only once on the second part, so we cannot tune on the test. We measure the real time of every question on our GPU, including the time the router needs to decide. Bandits run with 10 different random seeds. To check whether a difference is real or just luck, we use a bootstrap test with 10,000 resamples.

### Speaker 4 — slides 11–13

Let's start with the good news. We built an oracle, a cheater that always knows the best method for each question. It would gain 0.06 to 0.12 in quality over the best single method. So the potential is big.

Now the bad news. On SciFact and FiQA, no router captured any of this gain. On the Python docs, the simple hand-written rules captured about 30 percent. On this slide, each router is compared with the best fixed method, and each bar has an error range. All of these ranges cross zero. So no learned router clearly beats the best fixed method: the differences are inside the noise.

There was also one surprise. The LLM router actually makes sensible choices: about half of them match the oracle. But it needs about 450 milliseconds to decide, while the search itself takes only 11 to 23 milliseconds. Once the router has to pay for its own thinking time, it loses. A big model is the wrong tool for a small, fast decision.

### Speaker 5 — slides 14–17

So why didn't learning help? Three reasons. First, ties: often all three methods give the same score, and a classifier learns "BM25" from these ties and then always says BM25. Second, the winner is not visible in the question. Third, the average difference is small, about 0.03, while one question can swing by 0.4. That is too much noise for a few hundred training questions.

What did work was one strong, simple signal: exact names. If a question names a function, keyword search wins, and our rules use this.

So we changed the idea. Instead of making a choice per question, we learn what is stable for a whole dataset. First, fusion: we put BM25 and dense scores on the same scale and mix them with one weight. Second, a cascade: run BM25 first, and if its top result clearly stands out, stop there. If not, also run dense and mix. Both settings are learned on the training part. This beats the best single method on FiQA and Python docs, and on SciFact it keeps the same quality while being 26 percent faster. And it is not just cheap: stopping on random questions instead gives lower quality.

### Speaker 6 — slides 18–22

In the last step, we ran the embedding model directly inside our program. This gave us two modes. Fast mode is 2 to 2.6 times faster than the best single method, with the same or better quality. Quality mode is better on all three datasets, by up to 0.09, at the same speed as hybrid.

We also checked reliability with the NIST AI Risk Management checklist. The router fails most on finance "how" questions and on Python questions without function names, and the classifier is biased toward BM25. Everything is reproducible: one command runs any agent with any parameters, and we also have a small web demo. We can run it now with any parameters you choose.

To conclude: choosing a search method for each question has a big upside, but the question alone does not tell you the best choice. What works is learning a few stable settings, one mixing weight and one threshold, and this beats every fixed method. The code, results and report are on GitHub. Thank you, and we are happy to take your questions.
