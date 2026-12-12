"""Cascade on top of the improved fusion: continue branch = per-question CV nDCG of the s5 variant,
latency = current z-fusion latency + extra CPU ms (s6). Stop branch = current BM25."""
import sys, numpy as np
from common import *
import s4_cascade as s4

VARIANT = sys.argv[1] if len(sys.argv) > 1 else "everything"
EXTRA = {k: float(v) for k, v in (a.split("=") for a in sys.argv[2:])}  # e.g. scifact=0.3

for name in DS:
    d = Data(name)
    cm = counts(d)
    W, idf = bm25_weights(cm["uni"])
    Sb = bm25_scores(query_matrix(d, cm), W)
    P = np.load(CACHE / f"s5_perq_{name}.npz")
    nd_new = P[VARIANT]
    lat_new = d.lat_z + EXTRA.get(name, 0.0)
    j = int(np.where(ALPHAS == CUR_ALPHA[name])[0][0])
    ref_z = reward(P["ref"], d.lat_z)                         # current z-fusion (CV alpha)
    ref_c = np.load(CACHE / f"s4_cur_cascade_{name}.npy")     # current cascade (fixed alpha z-fusion + CV tau)
    print(f"[{name}] new fusion alone: reward={reward(nd_new, lat_new).mean():.4f} vs current z-fusion {fmt(boot(reward(nd_new, lat_new), ref_z))}")
    s4.run(d, Sb, cm, W.tocsc(), idf, d.bm25_ndcg_repo, nd_new, d.t_bm25, lat_new, f"current BM25 stop + {VARIANT}",
           ref_reward=ref_z, ref_cur=ref_c)
