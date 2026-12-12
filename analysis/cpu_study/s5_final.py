"""Combined candidate system, everything chosen jointly by 5-fold CV x 3 seeds on train:
BM25 config (k1, b, title weight) x fusion depth {100,1000} x alpha x Rocchio-centroid weight (m in {3,5})
x neighbour-smoothing weight. Then the BM25-first cascade on top (stop rules from s4).
Writes per-question CV nDCG to cache for the report."""
import itertools, numpy as np
from common import *
from knn import knn
import s4_cascade as s4

BM25_GRID = [("base", k1, b, 1, bg) for k1 in (0.4, 0.6, 0.9) for b in (0.3, 0.4, 0.6) for bg in (0.0, 0.5)]
DEPTHS, MS = (100, 1000), (3, 5)
WC, WN = (0.0, 0.2, 0.35, 0.5), (0.0, 0.1, 0.2)
# extra CPU ms vs current pipeline, from s6_timing (quiet machine); filled per dataset
EXTRA_MS = {}


def wgrid():
    rows, cols = [], []
    for wc in WC:
        for wn in WN:
            for a in ALPHAS:
                rows.append([a, 1 - a, wc, wn]); cols.append((a, wc, wn))
    return np.array(rows), cols


def run(name):
    d = Data(name); Sd = d.dense_scores(); NN = knn(name)
    cm = counts(d); Q = query_matrix(d, cm); Qb = query_matrix(d, cm, "bi")
    Wg, wcols = wgrid()
    cols, blocks, bm25_alone = [], [], {}
    for cfg in BM25_GRID:
        W, _ = bm25_weights(cm["uni"], *cfg[1:4])
        Sb = bm25_scores(Q, W)
        if cfg[4]:
            Wb, _ = bm25_weights(cm["bi"], *cfg[1:4])
            Sb = Sb + cfg[4] * bm25_scores(Qb, Wb)
        bm25_alone[cfg] = np.array([d.ndcg_full(i, Sb[i]) for i in range(d.nq)])
        for dep in DEPTHS:
            for m in MS:
                N = np.zeros((d.nq, len(wcols)))
                for i in range(d.nq):
                    sb, sd = Sb[i], Sd[i]
                    cand = np.union1d(top_k(sb, dep), top_k(sd, dep))
                    zb, zd = z(sb[cand]), z(sd[cand])
                    a1 = CUR_ALPHA[name]
                    fb = cand[np.argsort(-(a1 * zb + (1 - a1) * zd), kind="stable")[:m]]
                    X = np.stack([zb, zd, z(d.D[cand] @ d.D[fb].mean(0)), z(sd[NN[cand]].mean(1))])
                    N[i] = d.ndcg_rows(i, Wg @ X, d.gains(i, cand))
                blocks.append(N); cols += [(cfg, dep, m) + c for c in wcols]
    G = np.concatenate(blocks, 1)
    np.savez_compressed(CACHE / f"s5_{name}.npz", G=G, cols=np.array([repr(c) for c in cols]))
    return d, G, cols, bm25_alone


def subset(cols, f):
    return [k for k, c in enumerate(cols) if f(c)]


if __name__ == "__main__":
    for name in DS:
        d, G, cols, b_alone = run(name)
        base_cfg = ("base", 0.9, 0.4, 1, 0.0)
        cur = subset(cols, lambda c: c[0] == base_cfg and c[1] == 100 and c[2] == 3 and c[4] == 0 and c[5] == 0)
        ref = fixed_cv(G[:, cur])
        print(f"\n== {name}: current z-fusion CV={ref.mean():.4f}")
        variants = {
            "depth only (base bm25)": lambda c: c[0] == base_cfg and c[2] == 3 and c[4] == 0 and c[5] == 0,
            "bm25 grid only (d100)": lambda c: c[1] == 100 and c[2] == 3 and c[4] == 0 and c[5] == 0,
            "cen only (base, d100)": lambda c: c[0] == base_cfg and c[1] == 100 and c[5] == 0,
            "nbd only (base, d100)": lambda c: c[0] == base_cfg and c[1] == 100 and c[2] == 3 and c[4] == 0,
            "depth+cen+nbd (base bm25)": lambda c: c[0] == base_cfg,
            "bm25 grid + depth": lambda c: c[2] == 3 and c[4] == 0 and c[5] == 0,
            "bm25 grid (no bigram) + depth": lambda c: c[0][4] == 0 and c[2] == 3 and c[4] == 0 and c[5] == 0,
            "everything": lambda c: True,
        }
        res = {}
        for lab, f in variants.items():
            idx = subset(cols, f)
            r, ch = fixed_cv(G[:, idx], return_choice=True)
            from collections import Counter
            top = Counter(cols[idx[j]] for j in ch).most_common(2)
            jb = idx[int(G[:, idx].mean(0).argmax())]
            res[lab] = r
            print(f"{lab:28s} CV={r.mean():.4f} vs cur {fmt(boot(r, ref))}  full-train best {cols[jb]} ({G[:, jb].mean():.4f})  most-chosen {top[0][0]} x{top[0][1]}/15")
        np.savez(CACHE / f"s5_perq_{name}.npz", ref=ref, **{k.replace(' ', '_'): v for k, v in res.items()})
        # BM25 alone (for the cascade stop branch)
        Gb = np.stack([b_alone[c] for c in BM25_GRID], 1)
        rb = fixed_cv(Gb)
        print(f"BM25 alone: current={b_alone[base_cfg].mean():.4f}  CV-tuned={rb.mean():.4f} {fmt(boot(rb, b_alone[base_cfg]))}  best {BM25_GRID[int(Gb.mean(0).argmax())]}")
