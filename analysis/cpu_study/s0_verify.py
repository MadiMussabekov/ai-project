"""Check that common.py reproduces the repo BM25 and z-fusion on train."""
import time, numpy as np
from common import *
from arr.retrieval import BM25Index
for name in DS:
    t0 = time.time()
    d = Data(name)
    cm = counts(d)
    W, _ = bm25_weights(cm["uni"])
    Q = query_matrix(d, cm)
    Sb = bm25_scores(Q, W)
    ref = BM25Index([d.ds.doc_text(i) for i in range(d.nd)])
    err = max(np.abs(ref.scores(q) - Sb[i]).max() for i, q in enumerate(d.queries[:20]))
    N = zfusion_grid(d, Sb, d.dense_scores())
    cv = fixed_cv(N)
    print(name, d.nq, d.nd, f"maxerr={err:.2e}", "mine", N.mean(0)[[5,7]].round(4), "repo", d.repo_ndcg.mean(0)[[5,7]].round(4),
          "absdiff", np.abs(N - d.repo_ndcg).mean().round(5), "CV", cv.mean().round(4), "repoCV", fixed_cv(d.repo_ndcg).mean().round(4),
          f"lat_z={d.lat_z.mean():.2f} t_embed={d.t_embed.mean():.2f} t_dense={d.t_dense.mean():.2f} {time.time()-t0:.0f}s")
