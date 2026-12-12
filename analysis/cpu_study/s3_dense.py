"""Idea 3b: post-hoc transforms of the cached nomic embeddings (fit on the CORPUS only, no labels):
centering, all-but-the-top (remove top-D PCs), PCA truncation, (soft) PCA whitening.
Evaluated as dense-alone and inside z-fusion (alpha re-chosen); CV 5x3 on train."""
import time, numpy as np
from common import *


def variants(D):
    mu = D.mean(0)
    X = D - mu
    C = (X.T @ X) / len(X)
    lam, U = np.linalg.eigh(C)
    lam, U = lam[::-1], U[:, ::-1]
    out = {"orig": None, "center": (mu, np.eye(D.shape[1], dtype=np.float32))}
    for k in (1, 2, 3, 5, 10, 20):
        P = np.eye(D.shape[1]) - U[:, :k] @ U[:, :k].T
        out[f"abtt{k}"] = (mu, P.astype(np.float32))
    for dim in (128, 256, 384, 512):
        out[f"pca{dim}"] = (mu, U[:, :dim].astype(np.float32))
    for p in (0.25, 0.5):
        for dim in (256, 512, 768):
            out[f"white_p{p}_d{dim}"] = (mu, (U[:, :dim] * (lam[:dim] + 1e-6) ** -p).astype(np.float32))
    return out


def apply(T, X):
    if T is None:
        return X
    mu, P = T
    Y = (X - mu) @ P
    return (Y / (np.linalg.norm(Y, axis=1, keepdims=True) + 1e-12)).astype(np.float32)


if __name__ == "__main__":
    for name in DS:
        d = Data(name)
        cm = counts(d)
        W, _ = bm25_weights(cm["uni"])
        Sb = bm25_scores(query_matrix(d, cm), W)
        vs = variants(d.D)
        Gd, Gf, names, tms = [], [], [], {}
        for vn, T in vs.items():
            Dv, Vv = apply(T, d.D), apply(T, d.V)
            Sd = Vv @ Dv.T
            Gd.append([d.ndcg_full(i, Sd[i]) for i in range(d.nq)])
            Gf.append(zfusion_grid(d, Sb, Sd)); names.append(vn)
            # CPU time per query: transform query + full dense scoring + top-100
            def one(q, Dv=Dv, T=T):
                v = apply(T, q[None])[0]
                s = Dv @ v
                return top_k(s, 100)
            tms[vn] = timeit(one, [(d.V[i],) for i in range(min(200, d.nq))])
        Gd = np.array(Gd).T; Gf = np.stack(Gf, 1)
        np.savez_compressed(CACHE / f"s3_{name}.npz", Gd=Gd, Gf=Gf, names=np.array(names))
        ref = fixed_cv(Gf[:, 0]); ref_d = Gd[:, 0]
        print(f"\n== {name}: dense-orig={ref_d.mean():.4f}  z-fusion CV={ref.mean():.4f}  dense ms orig={tms['orig']:.2f}")
        for j, vn in enumerate(names):
            r = fixed_cv(Gf[:, j])
            print(f"{vn:16s} dense={Gd[:, j].mean():.4f} ({fmt(boot(Gd[:, j], ref_d))})  zfus CV={r.mean():.4f} vs cur {fmt(boot(r, ref))}  ms={tms[vn]:.2f}")
        r = fixed_cv(Gf.reshape(d.nq, -1))
        print(f"{'CV over all':16s} zfus CV={r.mean():.4f} vs cur {fmt(boot(r, ref))}")
