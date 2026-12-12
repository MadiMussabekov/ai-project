"""Ideas 2+3: better fusion. Stage A: normalisation (z / min-max / rank k) x depth (50..1000), 2 signals.
Stage B: extra CPU signals over the candidate pool (z-norm):
  rm3  = BM25 score of top-20 expansion terms from top-m docs of the first-pass z-fusion (RM3-style P(t|R))
  cen  = cosine of doc to centroid of top-m first-pass docs (dense Rocchio, its weight = beta)
  nbd  = mean dense score of the doc's 10 nearest corpus neighbours (doc-doc smoothing)
  nbb  = mean BM25 score of the doc's 10 nearest neighbours
Optionally with the tuned BM25 config from s1 (argument --bm25 tuned).
All parameters chosen by 5-fold CV x 3 seeds on train."""
import sys, json, itertools, numpy as np
from common import *
from knn import knn

TUNED = "--tuned" in sys.argv
TUNED_CFG = json.load(open(HERE / "tuned_bm25.json")) if TUNED else {}


def bm25_matrix(d, cfg=None):
    tk, k1, b, wt, bg = cfg or ("base", 0.9, 0.4, 1, 0.0)
    flags = {"base": (1, 1, 1), "nostem": (0, 1, 1), "nowhole": (1, 1, 0), "nosplit": (1, 0, 1)}[tk]
    cm = counts(d, *flags)
    W, _ = bm25_weights(cm["uni"], k1, b, wt)
    S = bm25_scores(query_matrix(d, cm, "uni", *flags), W)
    if bg:
        Wb, _ = bm25_weights(cm["bi"], k1, b, wt)
        S = S + bg * bm25_scores(query_matrix(d, cm, "bi", *flags), Wb)
    return S, cm, W


def rank_norm(x, k):
    r = np.empty(len(x)); r[np.argsort(-x, kind="stable")] = np.arange(len(x))
    return 1.0 / (k + r + 1)


def stage_a(d, Sb, Sd):
    """columns: (norm, depth, alpha)."""
    cols, out = [], []
    norms = ["z", "mm", "r10", "r30", "r60", "r100"]
    depths = [50, 100, 200, 1000]
    A = ALPHAS[:, None]
    for nm in norms:
        for dep in depths:
            cols += [(nm, dep, a) for a in ALPHAS]
    N = np.zeros((d.nq, len(cols)))
    for i in range(d.nq):
        sb, sd = Sb[i], Sd[i]
        row = []
        for nm in norms:
            for dep in depths:
                cand = np.union1d(top_k(sb, dep), top_k(sd, dep))
                g = d.gains(i, cand)
                if nm == "z":
                    xb, xd = z(sb[cand]), z(sd[cand])
                elif nm == "mm":
                    xb, xd = mm(sb[cand]), mm(sd[cand])
                else:
                    k = int(nm[1:]); xb, xd = rank_norm(sb[cand], k), rank_norm(sd[cand], k)
                row.append(d.ndcg_rows(i, A * xb + (1 - A) * xd, g))
        N[i] = np.concatenate(row)
    return N, cols


EXTRA = [0.1, 0.2, 0.35, 0.5]


def weight_grid():
    """rows: weights for [sb, sd, rm3, cen, nbd, nbb]."""
    W, cols = [], []
    extras = [()]  # no extra
    for j in range(4):
        extras += [((j, w),) for w in EXTRA]
    extras += [((0, w0), (1, w1)) for w0 in EXTRA for w1 in EXTRA]          # rm3 + cen
    extras += [((1, w1), (2, w2)) for w1 in EXTRA for w2 in EXTRA]          # cen + nbd
    for ex in extras:
        for a in ALPHAS:
            w = np.zeros(6); w[0], w[1] = a, 1 - a
            for j, v in ex:
                w[2 + j] = v
            W.append(w); cols.append((a,) + tuple(w[2:]))
    return np.array(W), cols


def signals(d, i, sb, sd, cm, Wbm, NN, m, depth=100, alpha1=None, nterms=20):
    alpha1 = CUR_ALPHA[d.name] if alpha1 is None else alpha1
    cand = np.union1d(top_k(sb, depth), top_k(sd, depth))
    zb, zd = z(sb[cand]), z(sd[cand])
    f1 = alpha1 * zb + (1 - alpha1) * zd
    fb = cand[np.argsort(-f1, kind="stable")[:m]]
    # RM3-style expansion: P(t|R) = mean over feedback docs of tf/len (whole doc = title+body)
    TF = cm["uni"]["t"][fb] + cm["uni"]["b"][fb]
    L = np.asarray(TF.sum(1)).ravel() + 1e-9
    p = np.asarray(TF.multiply(1.0 / L[:, None]).mean(0)).ravel()
    terms = top_k(p, nterms) if p.any() else np.array([], int)
    rm3 = np.asarray(Wbm[cand][:, terms] @ p[terms]).ravel() if len(terms) else np.zeros(len(cand))
    c = d.D[fb].mean(0)
    cen = d.D[cand] @ c
    nbd = sd[NN[cand]].mean(1)
    nbb = sb[NN[cand]].mean(1)
    X = np.stack([zb, zd, z(rm3), z(cen), z(nbd), z(nbb)])
    return cand, X


def stage_b(d, Sb, Sd, cm, Wbm, NN, ms=(3, 5, 10)):
    Wg, wcols = weight_grid()
    cols = [(m,) + c for m in ms for c in wcols]
    N = np.zeros((d.nq, len(cols)))
    for i in range(d.nq):
        row = []
        for m in ms:
            cand, X = signals(d, i, Sb[i], Sd[i], cm, Wbm, NN, m)
            row.append(d.ndcg_rows(i, Wg @ X, d.gains(i, cand)))
        N[i] = np.concatenate(row)
    return N, cols


if __name__ == "__main__":
    tag = "tuned" if TUNED else "base"
    for name in DS:
        d = Data(name); Sd = d.dense_scores()
        Sb, cm, Wbm = bm25_matrix(d, tuple(TUNED_CFG[name]) if TUNED else None)
        Sb0 = bm25_matrix(d)[0] if TUNED else Sb
        ref = fixed_cv(zfusion_grid(d, Sb0, Sd))            # current z-fusion, CV alpha
        NA, colsA = stage_a(d, Sb, Sd)
        NN = knn(name)
        NB, colsB = stage_b(d, Sb, Sd, cm, Wbm.tocsr(), NN)
        np.savez_compressed(CACHE / f"s2_{tag}_{name}.npz", NA=NA, NB=NB, colsA=np.array(colsA, object), colsB=np.array(colsB, object))
        print(f"\n== {name} ({tag} BM25)  current z-fusion CV = {ref.mean():.4f}")
        def rep(label, G, cols):
            r, ch = fixed_cv(G, return_choice=True)
            j = int(G.mean(0).argmax())
            print(f"{label:38s} CV={r.mean():.4f}  vs cur {fmt(boot(r, ref))}  full-train best {cols[j]} {G[:, j].mean():.4f}  chosen-set {len(set(ch))}")
            return r
        z100 = [k for k, c in enumerate(colsA) if c[0] == "z" and c[1] == 100]
        rep("A: z, depth100 (sanity, tuned bm25?)", NA[:, z100], [colsA[k] for k in z100])
        for nm in ["z", "mm", "r10", "r30", "r60", "r100"]:
            idx = [k for k, c in enumerate(colsA) if c[0] == nm]
            rep(f"A: norm={nm}, depth CV-chosen", NA[:, idx], [colsA[k] for k in idx])
        for dep in [50, 100, 200, 1000]:
            idx = [k for k, c in enumerate(colsA) if c[0] == "z" and c[1] == dep]
            rep(f"A: z, depth={dep}", NA[:, idx], [colsA[k] for k in idx])
        rep("A: all norm x depth x alpha", NA, colsA)
        groups = {"B: rm3 only": lambda c: c[3] == 0 and c[4] == 0 and c[5] == 0,
                  "B: cen (Rocchio) only": lambda c: c[2] == 0 and c[4] == 0 and c[5] == 0,
                  "B: nbd only": lambda c: c[2] == 0 and c[3] == 0 and c[5] == 0,
                  "B: nbb only": lambda c: c[2] == 0 and c[3] == 0 and c[4] == 0,
                  "B: rm3+cen": lambda c: c[4] == 0 and c[5] == 0,
                  "B: cen+nbd": lambda c: c[2] == 0 and c[5] == 0,
                  "B: everything": lambda c: True}
        for g, f in groups.items():
            for m in (3, 5, 10, None):
                idx = [k for k, c in enumerate(colsB) if f(c) and (m is None or c[0] == m)]
                rep(f"{g}, m={m or 'CV'}", NB[:, idx], [colsB[k] for k in idx])
