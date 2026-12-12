"""H1: post-embedding selection among result lists using post-retrieval features.
All post-embedding outputs pay hybrid latency (bm25+embed+dense+fuse) + 0.3 ms features."""
import numpy as np
from lib import *

ALPHA = 0.35  # z-union interpolation weight (H2)

def ccz(r, a=ALPHA):
    return cc_scores(r, a, "z")

res = {}
for name in DS:
    c = load(name); t, N, L, G = tables(c)
    n = len(t)
    X = pd.read_pickle(OUT / f"feats_{name}.pkl")
    Z = np.array([ndcg_from_scores(r, ccz(r)) for r in c["rows"]])
    post_lat = L[:, 2] + 0.3
    fixed = fixed_cv(G); hyb = G[:, 2]
    zr = Z - LAM * L[:, 2] / 100
    print(f"\n=== {name}: best fixed {fixed.mean():.4f} hybrid {hyb.mean():.4f} ccz-global {zr.mean():.4f}")
    for label, cols in (("3 lists", [N[:, 0], N[:, 1], N[:, 2]]), ("3 lists+ccz", [N[:, 0], N[:, 1], N[:, 2], Z])):
        Nq = np.stack(cols, 1)
        Gq = Nq - LAM * post_lat[:, None] / 100
        srt = np.sort(Nq, 1)
        print(f" [{label}] oracle ndcg {Nq.max(1).mean():.4f} (best col {Nq.mean(0).max():.4f}); "
              f"questions with unique winner {(srt[:, -1] - srt[:, -2] > 1e-9).mean():.2f}")
        for kind in ("ridge", "gbm", "logit"):
            R, C = route_cv(X.to_numpy(), Gq, kind)
            nd = np.mean([Nq[np.arange(n), C[s]] for s in range(3)], 0)
            ref = zr if Nq.shape[1] == 4 else fixed
            print(f"   {kind:5s} reward {R.mean():.4f} ndcg {nd.mean():.4f} | vs fixed {fmt(*boot(R, fixed))} vs hybrid {fmt(*boot(R, hyb))}"
                  + (f" vs ccz {fmt(*boot(R, zr))}" if Nq.shape[1] == 4 else "")
                  + f" | shares {np.bincount(C.ravel(), minlength=Nq.shape[1]) / C.size}")
