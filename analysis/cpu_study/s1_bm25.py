"""Idea 1: BM25 tuning per corpus (k1, b, title weight, stemming, identifier handling, bigrams).
Selection by 5-fold CV x 3 seeds on train; both BM25-alone and z-fusion (alpha re-chosen jointly)."""
import itertools, json, time, numpy as np
from common import *

TOKS = {"base": (1, 1, 1), "nostem": (0, 1, 1), "nowhole": (1, 1, 0), "nosplit": (1, 0, 1)}
K1 = [0.4, 0.6, 0.9, 1.2, 1.5, 2.0]
B = [0.2, 0.3, 0.4, 0.5, 0.6, 0.75, 0.9]
WT = [1, 1.5, 2, 3, 5]
K1s, Bs, WTs = [0.6, 0.9, 1.2, 1.5], [0.3, 0.4, 0.6, 0.75], [1, 2, 3]
BG = [0.1, 0.25, 0.5, 1.0]

res = {}
for name in DS:
    d = Data(name); Sd = d.dense_scores()
    cfgs, Gb, Gf = [], [], []
    for tk, flags in TOKS.items():
        cm = counts(d, *flags)
        Q = query_matrix(d, cm, "uni", *flags)
        Qb = query_matrix(d, cm, "bi", *flags)
        grid = itertools.product(K1, B, WT) if tk == "base" else itertools.product(K1s, Bs, WTs)
        for k1, b, wt in grid:
            W, _ = bm25_weights(cm["uni"], k1, b, wt)
            Sb = bm25_scores(Q, W)
            bgs = [0.0] + (BG if tk == "base" and k1 in K1s and b in Bs and wt in WTs else [])
            if len(bgs) > 1:
                Wb, _ = bm25_weights(cm["bi"], k1, b, wt)
                Sbi = bm25_scores(Qb, Wb)
            for bg in bgs:
                S = Sb + bg * Sbi if bg else Sb
                cfgs.append((tk, k1, b, wt, bg))
                Gb.append([d.ndcg_full(i, S[i]) for i in range(d.nq)])
                Gf.append(zfusion_grid(d, S, Sd))
        print(name, tk, len(cfgs), flush=True)
    Gb = np.array(Gb).T                      # nq x C
    Gf = np.stack(Gf, 1)                     # nq x C x A
    np.savez_compressed(CACHE / f"s1_{name}.npz", Gb=Gb, Gf=Gf, cfgs=np.array(cfgs, dtype=object))
    base = cfgs.index(("base", 0.9, 0.4, 1, 0.0))
    # references
    cv_bm25_cur = Gb[:, base]
    cv_z_cur = fixed_cv(Gf[:, base, :])
    out = {}
    for label, mask in [("all", np.ones(len(cfgs), bool)),
                        ("k1b_only", np.array([c[0] == "base" and c[3] == 1 and c[4] == 0 for c in cfgs])),
                        ("k1b_title", np.array([c[0] == "base" and c[4] == 0 for c in cfgs])),
                        ("base_tok_all", np.array([c[0] == "base" for c in cfgs]))]:
        idx = np.where(mask)[0]
        r_b, ch_b = fixed_cv(Gb[:, idx], return_choice=True)
        r_f, ch_f = fixed_cv(Gf[:, idx, :].reshape(d.nq, -1), return_choice=True)
        out[label] = {"bm25_cv": r_b.mean(), "bm25_vs_cur": fmt(boot(r_b, cv_bm25_cur)),
                      "fused_cv": r_f.mean(), "fused_vs_cur": fmt(boot(r_f, cv_z_cur)),
                      "bm25_choices": sorted({cfgs[idx[j]] for j in ch_b}, key=str)[:6],
                      "fused_choices": sorted({(cfgs[idx[j // len(ALPHAS)]], ALPHAS[j % len(ALPHAS)]) for j in ch_f}, key=str)[:6]}
    # whole-train best for reporting the recipe
    jb = int(Gb.mean(0).argmax()); jf = np.unravel_index(Gf.mean(0).argmax(), Gf.shape[1:])
    out["best_full_bm25"] = (cfgs[jb], Gb[:, jb].mean())
    out["best_full_fused"] = (cfgs[jf[0]], float(ALPHAS[jf[1]]), Gf[:, jf[0], jf[1]].mean())
    out["cur"] = {"bm25": cv_bm25_cur.mean(), "z_cv": cv_z_cur.mean()}
    # per tokenizer best (full train, fused) for intuition
    out["per_tok_best_fused"] = {tk: max(((cfgs[c], Gf[:, c].mean(0).max()) for c in range(len(cfgs)) if cfgs[c][0] == tk), key=lambda x: x[1]) for tk in TOKS}
    out["per_tok_best_bm25"] = {tk: max(((cfgs[c], Gb[:, c].mean()) for c in range(len(cfgs)) if cfgs[c][0] == tk), key=lambda x: x[1]) for tk in TOKS}
    res[name] = out
    for k, v in out.items():
        print(name, k, v)
