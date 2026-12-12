"""Build per-query candidate caches (TRAIN only).

For each train query: union of BM25 top-100 and dense top-100 (same as hybrid),
with BM25 score, dense score (full vectors -> defined for every candidate),
BM25 rank / dense rank (0-based, 1e9 if outside top-100), filename-boost flag,
relevance gain. Also score distribution stats over the whole corpus.
Saves analysis/cache_{ds}.pkl
"""
import sys, pickle, time, csv
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from arr.data import load_dataset
from arr.retrieval import Retriever, top_k, _QUERY_IDENT, rrf
from arr.evaluation import ndcg_at_k

OUT = ROOT / "data" / "cache" / "analysis"
OUT.mkdir(parents=True, exist_ok=True)
DEPTH = 100


def load_train(ds_name, ds):
    t = pd.read_csv(ROOT / f"data/cache/oracle_{ds_name}_train.csv", dtype={"qid": str})
    v = np.load(ROOT / f"data/cache/qvecs_{ds_name}_train.npy")
    assert len(t) == len(v)
    keep = t["qid"].isin(set(ds.qrels["train"])).to_numpy()
    return t[keep].reset_index(drop=True), v[keep]


def main(name):
    ds = load_dataset(name)
    t0 = time.time()
    R = Retriever(ds)
    print(name, "index built", round(time.time() - t0, 1), "s", flush=True)
    table, qv = load_train(name, ds)
    titles = [x.lower() for x in ds.titles]
    did2i = {d: i for i, d in enumerate(ds.doc_ids)}
    rows = []
    chk = []
    for j, r in table.iterrows():
        q = r["query"]
        rel = ds.qrels["train"][r["qid"]]
        sb = R.bm25.scores(q).astype(np.float64)
        sd = R.dense.scores(qv[j]).astype(np.float64)
        rb = top_k(sb, DEPTH); rd = top_k(sd, DEPTH)
        cand = np.unique(np.concatenate([rb, rd]))
        rank_b = np.full(len(cand), 10**9); rank_d = np.full(len(cand), 10**9)
        pos = {d: k for k, d in enumerate(cand)}
        for k, d in enumerate(rb): rank_b[pos[d]] = k
        for k, d in enumerate(rd): rank_d[pos[d]] = k
        idents = _QUERY_IDENT.findall(q.lower())
        boost = np.array([float(any(x in titles[d] for x in idents)) if idents else 0.0 for d in cand])
        gain = np.array([rel.get(ds.doc_ids[d], 0) for d in cand], dtype=float)
        ideal = sorted(rel.values(), reverse=True)[:10]
        idcg = sum(g / np.log2(i + 2) for i, g in enumerate(ideal))
        # corpus-level score stats (for QPP features)
        stats = dict(
            b_mean=sb.mean(), b_std=sb.std(), b_nz=(sb > 0).mean(), b_max=sb.max(),
            d_mean=sd.mean(), d_std=sd.std(), d_max=sd.max(),
            n_terms=len(R.bm25.term_ids(q)),
        )
        rows.append(dict(cand=cand, sb=sb[cand], sd=sd[cand], rank_b=rank_b, rank_d=rank_d,
                         boost=boost, gain=gain, idcg=idcg, stats=stats,
                         bm25_top=rb, dense_top=rd))
        # sanity: recompute table metrics
        if j < 200:
            ids = lambda rk: [ds.doc_ids[i] for i in rk]
            fused = rrf([rb, rd])
            if idents:
                for d in fused:
                    if any(x in titles[d] for x in idents):
                        fused[d] += 0.01
            rh = sorted(fused, key=fused.get, reverse=True)[:DEPTH]
            chk.append([ndcg_at_k(ids(rb), rel) - r["bm25_ndcg"], ndcg_at_k(ids(rd), rel) - r["dense_ndcg"],
                        ndcg_at_k(ids(rh), rel) - r["hybrid_ndcg"]])
    chk = np.abs(np.array(chk))
    print(name, "sanity max|diff| bm25/dense/hybrid:", chk.max(0).round(4), "share mismatch", (chk > 1e-6).mean(0).round(3))
    with open(OUT / f"cache_{name}.pkl", "wb") as f:
        pickle.dump(dict(table=table, qvecs=qv, rows=rows), f)
    print(name, "done", round(time.time() - t0, 1), "s", flush=True)


if __name__ == "__main__":
    for n in sys.argv[1:] or ["scifact", "pydocs", "fiqa"]:
        main(n)
