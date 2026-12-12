"""Quality of in-process query vectors searched against Ollama doc vectors (drop-in check).

usage: python quality_ip.py DATASET OLLAMA_MODEL IP_TAG
"""
import json
import sys

import numpy as np

from common import ALPHAS, CACHE, DS, bm25_index, cv_select, multi_zfuse_ndcg, top_k

name, om, tag = sys.argv[1:4]
ds = DS(name)
bm = bm25_index(ds)
D = np.load(CACHE / f"{name}_{om.replace(':', '_')}_docs.npy")
Qo = np.load(CACHE / f"{name}_{om.replace(':', '_')}_qtrain.npy")
Qi = np.load(CACHE / f"{name}_ip_{tag}_qtrain.npy")
bc = {}
bf = lambda qi: bc.setdefault(qi, bm.scores(ds.queries[qi]))
res = {"cos(ollama_q, inproc_q) min/mean": [float((Qo * Qi).sum(1).min()), float((Qo * Qi).sum(1).mean())]}
for lab, Q in (("ollama_q", Qo), ("inproc_q", Qi)):
    dn = np.mean([ds.ndcg(qi, top_k(D @ Q[qi], 10)) for qi in range(len(ds.qids))])
    N = multi_zfuse_ndcg(ds, [bf, lambda qi, Q=Q: D @ Q[qi]], np.stack([ALPHAS, 1 - ALPHAS], 1))
    oof, j, full = cv_select(N)
    res[lab] = {"dense": float(dn), "zfusion_cv": oof, "alpha": float(ALPHAS[j])}
print(name, om, tag, json.dumps(res))
