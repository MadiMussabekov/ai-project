"""Clean summary table: every row is per-question 5-fold x 3-seed CV on train, compared with the current
z-fusion (alpha CV-chosen) by paired bootstrap (10k). reward = nDCG - 0.05 * latency_ms / 100 with
latency = oracle t_bm25 + t_embed + t_dense + fuse (current) + measured extra CPU ms (s6_timing)."""
import numpy as np
from common import *
import s4_cascade as s4

EXTRA = {  # extra CPU ms per query vs current pipeline (s6_out.txt)
    "bm25fus": {"scifact": 0.09, "fiqa": 0.14, "pydocs": 0.12},          # bigram field upper bound; k1/b free
    "bm25fus_nobigram": {"scifact": 0.0, "fiqa": 0.0, "pydocs": 0.0},
    "depth_only_(base_bm25)": {"scifact": 0.37, "fiqa": 0.31, "pydocs": 0.27},
    "cen_only_(base,_d100)": {"scifact": 0.16, "fiqa": 0.24, "pydocs": 0.07},
    "nbd_only_(base,_d100)": {"scifact": 0.16, "fiqa": 0.24, "pydocs": 0.07},
    "depth+cen+nbd_(base_bm25)": {"scifact": 2.03, "fiqa": 2.49, "pydocs": 2.05},
    "everything": {"scifact": 2.1, "fiqa": 2.6, "pydocs": 2.1},
}

for name in DS:
    d = Data(name)
    cm = counts(d); W, idf = bm25_weights(cm["uni"]); Sb = bm25_scores(query_matrix(d, cm), W)
    P = dict(np.load(CACHE / f"s5_perq_{name}.npz"))
    ref_nd = P["ref"]; ref_r = reward(ref_nd, d.lat_z)
    F, ftm = s4.feats(d, Sb, cm, W.tocsc(), idf)
    X, names = F.to_numpy(float), list(F.columns)
    print(f"\n== {name}  current z-fusion: nDCG={ref_nd.mean():.4f} reward={ref_r.mean():.4f} lat={d.lat_z.mean():.2f}ms")

    def casc(nd_cont, lat_cont, method):
        r_stop = reward(d.bm25_ndcg_repo, d.t_bm25 + ftm)
        r_cont = reward(nd_cont, lat_cont + ftm)
        g, share = s4.cascade_cv(X, names, r_stop - r_cont, method)
        stop_frac = np.where(g != 0, 1, 0)
        return r_cont + g, share

    cur_c, sh = casc(ref_nd, d.lat_z, "cur")
    print(f"{'current cascade (b_peak)':34s} reward={cur_c.mean():.4f} stop={sh:.2f}  dReward vs z-fusion {fmt(boot(cur_c, ref_r))}")
    for k in ["bm25fus", "bm25fus_nobigram", "depth_only_(base_bm25)", "cen_only_(base,_d100)", "nbd_only_(base,_d100)",
              "depth+cen+nbd_(base_bm25)", "everything"]:
        nd = P[k]; lat = d.lat_z + EXTRA[k][name]; r = reward(nd, lat)
        print(f"{k:34s} nDCG={nd.mean():.4f} dNDCG {fmt(boot(nd, ref_nd))}  reward={r.mean():.4f} dR {fmt(boot(r, ref_r))}  +{EXTRA[k][name]:.2f}ms")
    for k in ["bm25fus", "bm25fus_nobigram"]:
        for m in ("cur", "logit"):
            rc, sh = casc(P[k], d.lat_z + EXTRA[k][name], m)
            print(f"{k + ' + cascade ' + m:34s} reward={rc.mean():.4f} stop={sh:.2f}  dR vs z-fusion {fmt(boot(rc, ref_r))}  vs current cascade {fmt(boot(rc, cur_c))}")
    for m in ("single", "logit", "gbm"):
        rc, sh = casc(ref_nd, d.lat_z, m)
        print(f"{'current fusion + cascade ' + m:34s} reward={rc.mean():.4f} stop={sh:.2f}  vs current cascade {fmt(boot(rc, cur_c))}")
