"""Final recipe check: BM25 (k1, b, bigram weight) tuned FOR z-fusion, depth 100, alpha re-chosen.
Extends the k1 grid below 0.4 (0.4 was the edge in s1/s5). 5-fold x 3 seeds CV on train.
Saves per-question CV nDCG as s5_perq_{ds}.npz key 'bm25fus' for the cascade script."""
import numpy as np
from collections import Counter
from common import *

GRID = [(k1, b, bg) for k1 in (0.1, 0.2, 0.3, 0.4, 0.6, 0.9) for b in (0.3, 0.4, 0.6) for bg in (0.0, 0.25, 0.5)]

for name in DS:
    d = Data(name); Sd = d.dense_scores()
    cm = counts(d); Q = query_matrix(d, cm); Qb = query_matrix(d, cm, "bi")
    blocks, Gb = [], []
    for k1, b, bg in GRID:
        W, _ = bm25_weights(cm["uni"], k1, b, 1)
        S = bm25_scores(Q, W)
        if bg:
            Wb, _ = bm25_weights(cm["bi"], k1, b, 1)
            S = S + bg * bm25_scores(Qb, Wb)
        blocks.append(zfusion_grid(d, S, Sd))
        Gb.append([d.ndcg_full(i, S[i]) for i in range(d.nq)])
    G = np.stack(blocks, 1)                       # nq x cfg x alpha
    Gb = np.array(Gb).T
    cols = [(c, a) for c in GRID for a in ALPHAS]
    base = GRID.index((0.9, 0.4, 0.0))
    ref = fixed_cv(G[:, base])
    print(f"\n== {name}: current z-fusion CV={ref.mean():.4f}")
    out = {}
    for lab, f in {"k1,b (no bigram)": lambda c: c[2] == 0, "k1,b,bigram": lambda c: True,
                   "k1>=0.4 only": lambda c: c[0] >= 0.4}.items():
        idx = [j for j, c in enumerate(GRID) if f(c)]
        Gs = G[:, idx].reshape(d.nq, -1)
        r, ch = fixed_cv(Gs, return_choice=True)
        cs = [(GRID[idx[j // len(ALPHAS)]], ALPHAS[j % len(ALPHAS)]) for j in ch]
        jb = int(Gs.mean(0).argmax())
        print(f"{lab:18s} CV={r.mean():.4f} vs cur {fmt(boot(r, ref))}  full-train best {GRID[idx[jb // len(ALPHAS)]]} a={ALPHAS[jb % len(ALPHAS)]} "
              f"({Gs[:, jb].mean():.4f})  most-chosen {Counter(cs).most_common(2)}")
        out[lab] = r
    # k1 profile (best alpha, full train) for the write-up
    prof = {k1: max(G[:, j].mean(0).max() for j, c in enumerate(GRID) if c[0] == k1) for k1 in (0.1, 0.2, 0.3, 0.4, 0.6, 0.9)}
    print("k1 profile (best b,bg,alpha on full train):", {k: round(v, 4) for k, v in prof.items()})
    # BM25 alone: chosen for the cascade stop branch
    rb = fixed_cv(Gb)
    print(f"BM25 alone CV-tuned={rb.mean():.4f} vs current {fmt(boot(rb, Gb[:, base]))}")
    P = dict(np.load(CACHE / f"s5_perq_{name}.npz")) if (CACHE / f"s5_perq_{name}.npz").exists() else {}
    P["bm25fus"] = out["k1,b,bigram"]; P["bm25fus_nobigram"] = out["k1,b (no bigram)"]; P["ref"] = ref
    np.savez(CACHE / f"s5_perq_{name}.npz", **P)
