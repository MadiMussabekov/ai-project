"""Cross-encoder reranking of z-fusion (nomic + BM25) top-k on TRAIN. Run with the work venv (torch CUDA).

usage: python rerank.py MODEL DATASET [DATASET ...]
Writes cache/rerank_{model}_{ds}.json and per-query arrays.
"""
import json
import sys
import time

import numpy as np
import torch
from sentence_transformers import CrossEncoder

from common import CACHE, DS, bm25_index, cv_select, top_k, z

KS = (10, 20, 50)
BETAS = np.round(np.arange(0, 1.0001, 0.1), 2)


def zfusion(ds, bm, D, Q, alpha):
    cands, fscores = [], []
    for qi, q in enumerate(ds.queries):
        sb, sd = bm.scores(q), D @ Q[qi]
        cand = np.union1d(top_k(sb, 100), top_k(sd, 100))
        f = alpha * z(sb[cand]) + (1 - alpha) * z(sd[cand])
        o = np.argsort(-f, kind="stable")[:100]
        cands.append(cand[o])
        fscores.append(f[o])
    return cands, fscores


def main():
    mname = sys.argv[1]
    params = json.loads((CACHE / "cascade_params.json").read_text())
    ce = CrossEncoder(mname, device="cuda", max_length=512, model_kwargs={"torch_dtype": torch.float16})
    safe = mname.replace("/", "__")
    for name in sys.argv[2:]:
        ds = DS(name)
        bm = bm25_index(ds)
        D = np.load(CACHE / f"{name}_nomic-embed-text_docs.npy")
        Q = np.load(CACHE / f"{name}_nomic-embed-text_qtrain.npy")
        alpha = params[name]["alpha"]
        cands, fsc = zfusion(ds, bm, D, Q, alpha)
        texts = lambda qi, k: [(ds.queries[qi], ds.doc_text(int(d))[:2000]) for d in cands[qi][:k]]
        for qi in range(5):  # warm-up
            ce.predict(texts(qi, 50), batch_size=64, show_progress_bar=False)
        # latency per k on up to 200 queries, sequential
        lat = {}
        nlat = min(200, len(ds.qids))
        for k in KS:
            ts = []
            for qi in range(nlat):
                t0 = time.perf_counter()
                ce.predict(texts(qi, k), batch_size=64, show_progress_bar=False)
                ts.append((time.perf_counter() - t0) * 1000)
            lat[k] = {"mean_ms": float(np.mean(ts)), "median_ms": float(np.median(ts)), "p95_ms": float(np.percentile(ts, 95))}
        # scores for top-50 of every query
        t0 = time.time()
        S = [np.asarray(ce.predict(texts(qi, 50), batch_size=64, show_progress_bar=False), dtype=np.float64)
             for qi in range(len(ds.qids))]
        tall = time.time() - t0
        base = np.array([ds.ndcg(qi, cands[qi]) for qi in range(len(ds.qids))])
        res = {"model": mname, "dataset": name, "alpha": alpha, "zf_ndcg": base.mean(), "score_all_s": tall, "k": {}}
        stop = np.load(CACHE / f"stop_{name}.npy")
        bm_nd = ds.table["bm25_ndcg"].to_numpy()
        perq = {"zf": base}
        for k in KS:
            pure = np.zeros(len(ds.qids))
            NB = np.zeros((len(ds.qids), len(BETAS)))
            for qi in range(len(ds.qids)):
                c, s, f = cands[qi], S[qi][:k], fsc[qi][:k]
                kk = len(s)
                pure[qi] = ds.ndcg(qi, np.concatenate([c[:kk][np.argsort(-s, kind="stable")], c[kk:]]))
                for b, beta in enumerate(BETAS):
                    m = beta * z(s) + (1 - beta) * z(f)
                    NB[qi, b] = ds.ndcg(qi, np.concatenate([c[:kk][np.argsort(-m, kind="stable")], c[kk:]]))
            oof, j, full = cv_select(NB)
            casc_pure = np.where(stop, bm_nd, pure)
            casc_int = np.where(stop, bm_nd, NB[:, j])
            res["k"][k] = {"pure_ndcg": pure.mean(), "interp_cv_ndcg": oof, "beta": float(BETAS[j]),
                           "interp_train_best": full, "lat": lat[k],
                           "cascade_pure_ndcg": casc_pure.mean(), "cascade_interp_ndcg": casc_int.mean(),
                           "cascade_rerank_share": float(1 - stop.mean()),
                           "cascade_added_ms": float((1 - stop.mean()) * lat[k]["mean_ms"])}
            perq[f"pure{k}"] = pure
            perq[f"interp{k}"] = NB[:, j]
        print(json.dumps(res, indent=1), flush=True)
        (CACHE / f"rerank_{safe}_{name}.json").write_text(json.dumps(res, indent=1))
        np.savez(CACHE / f"rerank_perq_{safe}_{name}.npz", **perq)


if __name__ == "__main__":
    main()
