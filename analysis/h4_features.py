"""H4: which features separate winners on NON-tied questions (AUC, 0.5 = useless); tie structure."""
import numpy as np
from sklearn.metrics import roc_auc_score
from lib import *

ALPHA = 0.35
for name in DS:
    c = load(name); t, N, L, G = tables(c)
    F = pd.read_pickle(OUT / f"feats_{name}.pkl")
    Z = np.array([ndcg_from_scores(r, cc_scores(r, ALPHA, "z")) for r in c["rows"]])
    allz = (N.max(1) == 0).mean(); allone = (N.min(1) == 1).mean()
    print(f"\n=== {name}: all-three-zero {allz:.2f}, all-three-perfect {allone:.2f}")
    for label, a, b, feats in (("bm25 beats dense", N[:, 0], N[:, 1], F.columns),
                               ("bm25 >= ccz (stop ok) [all q]", N[:, 0] + 1e-9 >= Z, None, BM25_SIDE)):
        if b is not None:
            m = a != b; y = (a > b)[m]
        else:
            m = np.ones(len(a), bool); y = a
        aucs = {f: roc_auc_score(y, F[f].to_numpy()[m]) for f in feats if F[f].to_numpy()[m].std() > 0}
        top = sorted(aucs.items(), key=lambda kv: -abs(kv[1] - 0.5))[:6]
        print(f"  {label} (n={m.sum()}, pos={y.mean():.2f}): " + ", ".join(f"{k}={v:.2f}" for k, v in top))
    # PRF actions in the table (not part of the router)
    print(f"  PRF: bm25_prf ndcg {t.bm25_prf_ndcg.mean():.4f} vs bm25 {N[:,0].mean():.4f}; dense_prf {t.dense_prf_ndcg.mean():.4f} vs dense {N[:,1].mean():.4f}")
