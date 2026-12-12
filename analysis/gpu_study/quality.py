"""Train nDCG@10: dense-only, z-fusion with BM25 (alpha by 5-fold CV), and BM25 + 2 embedders.

usage: python quality.py DATASET model1 [model2 ...] [--pairs]
"""
import itertools
import json
import sys

import numpy as np

from common import ALPHAS, CACHE, DS, bm25_index, cv_select, multi_zfuse_ndcg, simplex, top_k


def safe(m):
    return m.replace(":", "_")


def main():
    name = sys.argv[1]
    models = [a for a in sys.argv[2:] if not a.startswith("--")]
    ds = DS(name)
    bm = bm25_index(ds)
    bcache = {}

    def bfn(qi):
        if qi not in bcache:
            bcache[qi] = bm.scores(ds.queries[qi])
        return bcache[qi]

    vec = {m: (np.load(CACHE / f"{name}_{safe(m)}_docs.npy"), np.load(CACHE / f"{name}_{safe(m)}_qtrain.npy"))
           for m in models}
    fns = {m: (lambda qi, D=D, Q=Q: D @ Q[qi]) for m, (D, Q) in vec.items()}
    res = {}
    bm_nd = np.array([ds.ndcg(qi, top_k(bfn(qi), 10)) for qi in range(len(ds.qids))])
    res["bm25"] = {"ndcg": bm_nd.mean()}
    perq = {"bm25": bm_nd}
    for m in models:
        dn = np.array([ds.ndcg(qi, top_k(fns[m](qi), 10)) for qi in range(len(ds.qids))])
        W = np.stack([ALPHAS, 1 - ALPHAS], 1)
        N = multi_zfuse_ndcg(ds, [bfn, fns[m]], W)
        oof, j, full = cv_select(N)
        res[m] = {"dense": dn.mean(), "zfusion_cv": oof, "alpha": float(ALPHAS[j]), "zfusion_train_best": full}
        perq[f"{m}|dense"] = dn
        perq[f"{m}|zf"] = N[:, j]
        np.save(CACHE / f"zfN_{name}_{safe(m)}.npy", N)
        print(name, m, json.dumps({k: round(v, 4) for k, v in res[m].items()}), flush=True)
    if "--pairs" in sys.argv:
        W3 = simplex(3, 0.05)
        for m1, m2 in itertools.combinations(models, 2):
            N = multi_zfuse_ndcg(ds, [bfn, fns[m1], fns[m2]], W3)
            oof, j, full = cv_select(N)
            k = f"{m1}+{m2}"
            res[k] = {"zfusion3_cv": oof, "w": W3[j].tolist(), "train_best": full}
            perq[f"{k}|zf3"] = N[:, j]
            print(name, k, json.dumps(res[k]), flush=True)
    out = CACHE / f"quality_{name}.json"
    old = json.loads(out.read_text()) if out.exists() else {}
    old.update(res)
    out.write_text(json.dumps(old, indent=1))
    np.savez(CACHE / f"perq_{name}_{'_'.join(safe(m) for m in models)}.npz", **perq)


if __name__ == "__main__":
    main()
