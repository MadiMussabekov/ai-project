"""H3: BM25-first cascade. Stage (a) uses BM25-side features only (pre-retrieval + BM25 QPP);
if predicted r(bm25) - r(post) > margin, stop; else embed and output ccz fusion (H2) [or hybrid]."""
import numpy as np
from lib import *

ALPHA = 0.35
for name in DS:
    c = load(name); t, N, L, G = tables(c); n = len(t)
    X = pd.read_pickle(OUT / f"feats_{name}.pkl")[BM25_SIDE].to_numpy()
    Z = np.array([ndcg_from_scores(r, cc_scores(r, ALPHA, "z")) for r in c["rows"]])
    fixed = fixed_cv(G)
    lat_b = L[:, 0] + 0.1            # bm25 + bm25-side features
    lat_p = L[:, 2] + 0.1            # full pipeline (fusion cost ~ RRF cost)
    print(f"\n=== {name}: fixed bm25 r={G[:,0].mean():.4f} dense {G[:,1].mean():.4f} hybrid {G[:,2].mean():.4f}; "
          f"ccz r={(Z - LAM*L[:,2]/100).mean():.4f}; embed cost in reward {(LAM*(L[:,2]-L[:,0])/100).mean():.4f}")
    for post_name, Npost in (("ccz", Z), ("hybrid", N[:, 2])):
        G2 = np.stack([Npost - LAM * lat_p / 100, N[:, 0] - LAM * lat_b / 100], 1)
        orc = G2.max(1)
        tie = np.isclose(Npost, N[:, 0]).mean()
        print(f" post={post_name}: oracle cascade r={orc.mean():.4f} (always-post {G2[:,0].mean():.4f}); "
              f"bm25 ndcg == post ndcg on {tie:.2f}, bm25 strictly better on {(N[:,0] > Npost + 1e-9).mean():.2f}")
        for kind in ("ridge", "gbm"):
            R, C, S = route_cv(X, G2, kind, return_scores=True, default=0)
            print(f"   {kind}: reward {R.mean():.4f} stop-share {(C == 1).mean():.2f} | vs always-post {fmt(*boot(R, G2[:, 0]))}"
                  f" vs best fixed {fmt(*boot(R, fixed))}")
            if post_name == "ccz" and kind == "ridge":
                # Pareto sweep over threshold on OOF scores (avg over seeds)
                print("   Pareto (stop if pred>tau):  tau   stop%  ndcg   lat_ms  reward | random-stop ndcg at same stop%")
                for tau in (-0.3, -0.15, -0.1, -0.05, -0.02, 0.0, 0.02, 1):
                    nd, la = [], []
                    for s in range(len(SEEDS)):
                        st = S[s][:, 1] > tau
                        nd.append(np.where(st, N[:, 0], Npost).mean()); la.append(np.where(st, lat_b, lat_p).mean())
                        sh = st.mean()
                    nd, la = np.mean(nd), np.mean(la)
                    rnd = sh * N[:, 0].mean() + (1 - sh) * Npost.mean()
                    print(f"      {tau:+.2f}  {sh*100:5.1f}  {nd:.4f}  {la:6.2f}  {nd - LAM*la/100:.4f} | {rnd:.4f}")
