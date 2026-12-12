"""CPU time per query (ms, time.perf_counter, mean over train queries) of each candidate step,
implemented the way it would run in the system (one query at a time, full score vectors)."""
import time, numpy as np
from common import *
from knn import knn
from s3_dense import variants, apply


def zf(sb, sd, a, depth):
    cand = np.union1d(top_k(sb, depth), top_k(sd, depth))
    f = a * z(sb[cand]) + (1 - a) * z(sd[cand])
    o = np.argsort(-f, kind="stable")[:100]
    return cand[o]


def zf_cen_nbd(sb, sd, a, depth, D, NN, m, wc, wn, a1):
    cand = np.union1d(top_k(sb, depth), top_k(sd, depth))
    zb, zd = z(sb[cand]), z(sd[cand])
    f1 = a1 * zb + (1 - a1) * zd
    fb = cand[np.argsort(-f1, kind="stable")[:m]]
    cen = D[cand] @ D[fb].mean(0)
    nbd = sd[NN[cand]].mean(1)
    f = a * zb + (1 - a) * zd + wc * z(cen) + wn * z(nbd)
    return cand[np.argsort(-f, kind="stable")[:100]]


if __name__ == "__main__":
    for name in DS:
        d = Data(name)
        cm = counts(d)
        W, _ = bm25_weights(cm["uni"]); Wc = W.tocsc()
        W3, _ = bm25_weights(cm["uni"], 1.5, 0.75, 3); W3c = W3.tocsc()
        Wb, _ = bm25_weights(cm["bi"]); Wbc = Wb.tocsc()
        voc, vocb = cm["uni"]["vocab"], cm["bi"]["vocab"]
        n = min(300, d.nq)
        qs = d.queries[:n]
        ids = [[voc[t] for t in tok(q)[0] if t in voc] for q in qs]
        bids = [[vocb[t] for t in tok(q)[1] if t in vocb] for q in qs]
        NN = knn(name)

        def bm(i, M=Wc):
            return np.asarray(M[:, ids[i]].sum(axis=1)).ravel() if ids[i] else np.zeros(d.nd, np.float32)

        def bm_bi(i):
            s = bm(i)
            return s + 0.25 * np.asarray(Wbc[:, bids[i]].sum(axis=1)).ravel() if bids[i] else s

        def tokq(i):
            return tok(qs[i])
        SB = [bm(i) for i in range(n)]
        SD = [d.D @ d.V[i] for i in range(n)]
        a = CUR_ALPHA[name]
        T = {}
        T["tokenize query"] = timeit(tokq, [(i,) for i in range(n)])
        T["bm25 scores (current)"] = timeit(bm, [(i,) for i in range(n)])
        T["bm25 scores (title wt 3)"] = timeit(lambda i: bm(i, W3c), [(i,) for i in range(n)])
        T["bm25 + bigram field"] = timeit(bm_bi, [(i,) for i in range(n)])
        T["dense scores 768d"] = timeit(lambda i: d.D @ d.V[i], [(i,) for i in range(n)])
        T512 = variants(d.D)["pca512"]; D512 = apply(T512, d.D)
        T["dense scores pca512 (incl. q transform)"] = timeit(lambda i: D512 @ apply(T512, d.V[i][None])[0], [(i,) for i in range(n)])
        T["zfuse depth100"] = timeit(lambda i: zf(SB[i], SD[i], a, 100), [(i,) for i in range(n)])
        T["zfuse depth1000"] = timeit(lambda i: zf(SB[i], SD[i], a, 1000), [(i,) for i in range(n)])
        T["zfuse100 + cen(m5) + nbd"] = timeit(lambda i: zf_cen_nbd(SB[i], SD[i], a, 100, d.D, NN, 5, 0.35, 0.1, a), [(i,) for i in range(n)])
        T["zfuse1000 + cen(m5) + nbd"] = timeit(lambda i: zf_cen_nbd(SB[i], SD[i], a, 1000, d.D, NN, 5, 0.35, 0.1, a), [(i,) for i in range(n)])
        print(f"\n== {name} (n={n})")
        for k, v in T.items():
            print(f"  {k:42s} {v:7.3f} ms")
