# Short defense speech (8–9 minutes)

Simple words, about 130 words per minute. Slide numbers match `Defense_Adaptive_Retrieval_Routing.pptx`.
Questions and live runs come after this; see `defense_script.md` for the Q&A.

| Speaker | Who | Slides | Time |
|---|---|---|---|
| Speaker 1 | Madi Mussabekov | 1–2, 8, 14, 16–18, 21–22 | ~3:30 |
| Speaker 2 | Altair Kabdrakhmanov | 3–4 | ~1:05 |
| Speaker 3 | Aslanbek Assylbekov | 5–7 | ~1:10 |
| Speaker 4 | Azat Amen | 9, 15 | ~1:00 |
| Speaker 5 | Azat Abutalifov | 10–12 | ~1:05 |
| Speaker 6 | Shyngys Utzhanov | 13, 19–20 | ~0:55 |

---

### Speaker 1 — slides 1–2

Good afternoon. Our project is "Adaptive Retrieval Routing for RAG".
RAG means: before a chatbot answers, it first searches a set of documents and gives the best pieces to the language model.
If the search finds the wrong pages, the answer is wrong. So the search step matters.
Our question is simple: can an AI agent learn which search method to use for each question?
We will show the problem, related work, our agents, the data, the results, how we improved them, and a short demo.

### Speaker 2 — slides 3–4

There are three common ways to search.
**BM25** is keyword search. It is very fast, under one millisecond, and it is best when the question has an exact name, like `json.dumps`.
**Dense** search turns text into numbers that capture meaning, so it finds the right page even when the words are different. But it is slower, 10 to 20 milliseconds.
**Hybrid** runs both and merges the two lists. Most companies use hybrid for every question.
But no method wins everywhere. So for each question our agent picks one of the three.
We score each choice with a **reward**: search quality minus a small penalty for time.
Quality is **nDCG@10**: a number from 0 to 1 that says how high the right documents are in the top 10.
The agent makes one choice per question and sees only the result of that choice. In AI terms, this is a **contextual bandit** problem.

### Speaker 3 — slides 5–7

Most related papers, like Self-RAG and Adaptive-RAG, decide *whether* to search, or how many times.
Very few decide *which* search method to use, and almost nobody counts the time the router itself spends on deciding. That is our gap.
Our system works like this. A question comes in. We describe it with 27 numbers: its length, its type, how rare its words are, and so on.
The router looks at these numbers and picks BM25, dense or hybrid. Then we search, and llama3.1 writes an answer with sources.
We compared all the agent types from the course on the same task:
hand-written if-then rules and an LLM that picks the tool, which do not learn;
a classifier and a reward predictor, which learn offline from examples;
bandits that learn online by trying;
and Q-learning for a two-step version.

### Speaker 1 — slide 8

Two algorithms in more detail.
**LinUCB** predicts the reward of each action from the question's numbers. It picks the best prediction plus a bonus.
The bonus is big when a question looks new, so the agent explores there. As it learns, the bonus shrinks.
**Q-learning** solves a two-step version: first try cheap BM25, then decide to stop, rewrite the question, or call a stronger search.

### Speaker 4 — slide 9

We used three datasets.
SciFact has scientific claims. FiQA has finance questions from forums, about 57 thousand posts.
The third is our own: about 3,000 passages from the Python documentation.
For it, llama3.1 wrote questions from a given passage. Half of them name an exact function, and half avoid names.
We read all 300 questions by hand and removed 18 bad ones.
Our basic search scores match the published numbers, so the setup is correct.

### Speaker 5 — slides 10–12

How we tested. Agents learn on one part of each dataset and are scored once on a separate part.
We measure real time on our GPU for every question. Bandits run with 10 random seeds.
A bootstrap test with 10,000 resamples tells us if a difference is real or just luck.
First, the good news. An **oracle**, a cheater that knows the best action for every question, would gain 0.06 to 0.12 over the best single method. So the upside is big.
Now the bad news. On SciFact and FiQA, no router captured any of it. On Python docs, simple rules captured about 30 percent.
No learned router clearly beats the best fixed method. The differences are inside the noise.

### Speaker 6 — slide 13

One surprise. The LLM router makes sensible choices: about half of them match the oracle.
But it needs about 450 milliseconds to decide, and the search itself takes only 11 to 23.
Once it pays for its own thinking time, it loses. A big model is a bad tool for a small, fast decision.

### Speaker 1 — slide 14

Why didn't learning help more? There are three reasons.
First, **ties**. Often all three methods give the same score. A classifier learns "BM25" from these ties and then always says BM25.
Second, the winner is not visible in the question. Even BM25's own scores do not predict it.
Third, the average difference is small, about 0.03, while one question can swing by 0.4. A few hundred training questions are too few for that much noise.

### Speaker 4 — slide 15

What worked was one strong, simple signal: exact names.
If a question names a function, like `json.dumps`, keyword search wins.
Our rules use this. On Python docs they reach 0.778 quality in 5.7 milliseconds, while hybrid gets 0.743 in 11.6.

### Speaker 1 — slides 16–18

So we changed the idea. Instead of a choice per question, we learn what is stable for a whole dataset.
Two simple things.
**Fusion**: put the BM25 and dense scores on the same scale and mix them with one weight, learned on the training part.
**Cascade**: run BM25 first. If its top result clearly stands out, stop. If not, also run dense and mix.
On the test part this gives plus 0.022 on FiQA and plus 0.037 on Python docs over the best single method. On SciFact the quality is the same, and the system is 26 percent faster.
The cascade is not just cheap. If we stop the same share of questions at random, quality drops. So it stops on the right questions.
Last, we ran the embedding model inside our program. This gives two modes.
**Fast mode** is 2 to 2.6 times faster than the best single method, with the same or better quality.
**Quality mode** is better on all three datasets, up to plus 0.09, at the speed of hybrid.

### Speaker 6 — slides 19–20

We checked reliability with the NIST AI Risk Management checklist.
The router fails most on finance "how" questions and on Python questions without function names. The classifier is biased toward BM25.
Everything is reproducible: one command runs any agent with any parameters, and there is a small web demo.
We can run it now with any parameters you choose.

### Speaker 1 — slides 21–22

To conclude: choosing a search method per question has a big upside, but the question alone does not reveal the best choice.
What works is learning a few stable settings, one mixing weight and one threshold. They beat every fixed method.
The code, results and report are on GitHub. Thank you. We are happy to take your questions.
