# Reliability check (NIST AI RMF, Measure function)

Router: LinUCB, lambda = 0.05. Test splits only.

## 1. Failure modes: mean nDCG@10 lost vs oracle

|                          |   count |   mean |
|:-------------------------|--------:|-------:|
| ('fiqa', 'how')          |      99 |  0.159 |
| ('fiqa', 'statement')    |     253 |  0.091 |
| ('fiqa', 'wh_other')     |      25 |  0.079 |
| ('fiqa', 'what')         |      97 |  0.086 |
| ('fiqa', 'why')          |      45 |  0.056 |
| ('fiqa', 'yesno')        |     129 |  0.087 |
| ('pydocs', 'how')        |      66 |  0.142 |
| ('pydocs', 'statement')  |       7 |  0.214 |
| ('pydocs', 'wh_other')   |       1 |  0     |
| ('pydocs', 'what')       |      75 |  0.11  |
| ('pydocs', 'yesno')      |       1 |  0.631 |
| ('scifact', 'statement') |     300 |  0.09  |

|                    |   count |   mean |
|:-------------------|--------:|-------:|
| ('fiqa', False)    |     626 |  0.1   |
| ('fiqa', True)     |      22 |  0.018 |
| ('pydocs', False)  |      73 |  0.164 |
| ('pydocs', True)   |      77 |  0.101 |
| ('scifact', False) |     233 |  0.099 |
| ('scifact', True)  |      67 |  0.06  |

Worst 5 questions:

| dataset   | query                                                                                                  | chosen   | oracle   |   ndcg_loss |
|:----------|:-------------------------------------------------------------------------------------------------------|:---------|:---------|------------:|
| scifact   | Venules have a thinner or absent smooth layer compared to arterioles.                                  | dense    | bm25     |           1 |
| fiqa      | Can vet / veterinary bills be considered deductions (tax-deductible) for Income Tax purposes [Canada]? | hybrid   | dense    |           1 |
| scifact   | The one-child policy has been successful in lowering population growth.                                | dense    | bm25     |           1 |
| fiqa      | How to find cheaper alternatives to a traditional home telephone line?                                 | bm25     | dense    |           1 |
| fiqa      | Regarding Australian CBS takeover of TEN                                                               | hybrid   | bm25     |           1 |

## 2. Domain bias: action shares when trained on one corpus, tested on another

| router     | train_on   | test_on   |   ndcg |   share_bm25 |   share_dense |   share_hybrid |
|:-----------|:-----------|:----------|-------:|-------------:|--------------:|---------------:|
| classifier | scifact    | scifact   |  0.69  |        0.98  |         0.02  |          0     |
| linucb     | scifact    | scifact   |  0.716 |        0.24  |         0.38  |          0.38  |
| classifier | scifact    | fiqa      |  0.266 |        0.818 |         0.182 |          0     |
| linucb     | scifact    | fiqa      |  0.361 |        0.003 |         0.528 |          0.469 |
| classifier | scifact    | pydocs    |  0.725 |        0.827 |         0.173 |          0     |
| linucb     | scifact    | pydocs    |  0.712 |        0.053 |         0.473 |          0.473 |
| classifier | fiqa       | scifact   |  0.687 |        0.997 |         0.003 |          0     |
| linucb     | fiqa       | scifact   |  0.721 |        0.197 |         0.45  |          0.353 |
| classifier | fiqa       | fiqa      |  0.271 |        0.818 |         0.177 |          0.005 |
| linucb     | fiqa       | fiqa      |  0.35  |        0.057 |         0.543 |          0.4   |
| classifier | fiqa       | pydocs    |  0.693 |        0.72  |         0.28  |          0     |
| linucb     | fiqa       | pydocs    |  0.76  |        0.54  |         0.36  |          0.1   |
| classifier | pydocs     | scifact   |  0.684 |        1     |         0     |          0     |
| linucb     | pydocs     | scifact   |  0.739 |        0     |         0.01  |          0.99  |
| classifier | pydocs     | fiqa      |  0.248 |        0.941 |         0.059 |          0     |
| linucb     | pydocs     | fiqa      |  0.346 |        0.082 |         0.27  |          0.648 |
| classifier | pydocs     | pydocs    |  0.736 |        0.82  |         0.18  |          0     |
| linucb     | pydocs     | pydocs    |  0.72  |        0.66  |         0.247 |          0.093 |

## 3. Latency tail (ms)

| dataset   | router            |   lat_mean |   lat_p95 |
|:----------|:------------------|-----------:|----------:|
| scifact   | always-bm25       |        0.6 |       0.8 |
| scifact   | always-dense      |       14.6 |      17.2 |
| scifact   | always-hybrid     |       15.3 |      18   |
| scifact   | random            |       10.4 |      17.2 |
| scifact   | rules             |       11.7 |      17.9 |
| scifact   | classifier        |       14.4 |      17.1 |
| scifact   | reward-regression |       14.9 |      18   |
| scifact   | eps-greedy        |        0.6 |       0.8 |
| scifact   | lin-eps-greedy    |       14.7 |      17.4 |
| scifact   | linucb            |       14.7 |      17.4 |
| scifact   | llm-zero-shot     |      477   |     549.8 |
| scifact   | oracle            |        5   |      16.6 |
| scifact   | q-learning (MDP)  |        9   |      17.4 |
| fiqa      | always-bm25       |        0.7 |       1   |
| fiqa      | always-dense      |       22.4 |      27.1 |
| fiqa      | always-hybrid     |       23.3 |      28.1 |
| fiqa      | random            |       15.3 |      26.7 |
| fiqa      | rules             |       22.2 |      27.6 |
| fiqa      | classifier        |       19   |      24.7 |
| fiqa      | reward-regression |       22.5 |      27.2 |
| fiqa      | eps-greedy        |       22.4 |      27.1 |
| fiqa      | lin-eps-greedy    |       21.9 |      27.4 |
| fiqa      | linucb            |       22.2 |      27.6 |
| fiqa      | llm-zero-shot     |      424.4 |     489.7 |
| fiqa      | oracle            |       12.8 |      26.5 |
| fiqa      | q-learning (MDP)  |       20.5 |      26.9 |
| pydocs    | always-bm25       |        0.3 |       0.5 |
| pydocs    | always-dense      |       11.2 |      13.3 |
| pydocs    | always-hybrid     |       11.6 |      13.9 |
| pydocs    | random            |        8.2 |      13.2 |
| pydocs    | rules             |        5.8 |      13   |
| pydocs    | classifier        |       11.1 |      13.3 |
| pydocs    | reward-regression |       11.5 |      13.6 |
| pydocs    | eps-greedy        |       11.6 |      13.9 |
| pydocs    | lin-eps-greedy    |       11.3 |      13.6 |
| pydocs    | linucb            |       11.3 |      13.8 |
| pydocs    | llm-zero-shot     |      413.3 |     505.3 |
| pydocs    | oracle            |        4   |      12.3 |
| pydocs    | q-learning (MDP)  |       11.5 |      13.7 |

## 4. Answer faithfulness (LLM judge, llama3.1:8b)

| dataset   |   faithful |   answers_question |
|:----------|-----------:|-------------------:|
| fiqa      |       0.6  |               0.75 |
| pydocs    |       0.8  |               0.95 |
| scifact   |       0.25 |               0.3  |

Caveat: the judge is the same model family as the generator, so it is lenient; treat these numbers as an upper bound.
