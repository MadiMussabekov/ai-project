"""End-to-end CV (5 folds x 3 seeds, train only) of the recommended recipe:
  1) z-score interpolation fusion, alpha chosen on the training fold (grid 0.05);
  2) optional BM25-first cascade: (a) ridge on BM25-side features, (b) single-feature b_peak threshold.
Then fit everything on the full train split and print the parameters to implement."""
import numpy as np
from lib import *

A = np.round(np.arange(0, 1.01, 0.05), 2)
for name in DS:
    c = load(name); t, N, L, G = tables(c); n = len(t)
    F = pd.read_pickle(OUT / f"feats_{name}.pkl")
    Xa = F[BM25_SIDE].to_numpy(); peak = F["b_peak"].to_numpy()
    M = np.array([[ndcg_from_scores(r, cc_scores(r, a, "z")) for a in A] for r in c["rows"]])
    lat_b = L[:, 0] + 0.1; lat_p = L[:, 2] + 0.1
    RM = M - LAM * lat_p[:, None] / 100
    rb = N[:, 0] - LAM * lat_b / 100
    fixed = fixed_cv(G); hyb = G[:, 2]
    out = {k: np.zeros((3, n)) for k in ("fusion", "casc_ridge", "casc_peak")}
    nd = {k: np.zeros((3, n)) for k in out}
    for si, sd in enumerate(SEEDS):
        for te in folds(n, sd):
            tr = np.setdiff1d(np.arange(n), te)
            j = RM[tr].mean(0).argmax()
            out["fusion"][si, te] = RM[te, j]; nd["fusion"][si, te] = M[te, j]
            G2 = np.stack([RM[:, j], rb], 1)
            # ridge cascade (margin tuned on inner OOF)
            oof = np.zeros(len(tr))
            for ite in folds(len(tr), 100 + sd):
                itr = np.setdiff1d(np.arange(len(tr)), ite)
                mdl = make_model("ridge").fit(Xa[tr][itr], (G2[tr][itr, 1] - G2[tr][itr, 0]))
                oof[ite] = mdl.predict(Xa[tr][ite])
            margins = MARGINS["ridge"]
            vals = [np.where(oof > m, G2[tr, 1], G2[tr, 0]).mean() for m in margins]
            m = margins[int(np.argmax(vals))]
            mdl = make_model("ridge").fit(Xa[tr], G2[tr, 1] - G2[tr, 0])
            st = mdl.predict(Xa[te]) > m
            out["casc_ridge"][si, te] = np.where(st, G2[te, 1], G2[te, 0])
            nd["casc_ridge"][si, te] = np.where(st, N[te, 0], M[te, j])
            # single-feature cascade: stop if b_peak > tau (tau from train-fold quantiles)
            cands = np.unique(np.quantile(peak[tr], np.linspace(0.3, 1.0, 36)))
            vals = [np.where(peak[tr] > tau, G2[tr, 1], G2[tr, 0]).mean() for tau in cands]
            tau = cands[int(np.argmax(vals))]
            st = peak[te] > tau
            out["casc_peak"][si, te] = np.where(st, G2[te, 1], G2[te, 0])
            nd["casc_peak"][si, te] = np.where(st, N[te, 0], M[te, j])
    print(f"\n=== {name} (n={n}) best fixed r={fixed.mean():.4f}  hybrid r={hyb.mean():.4f} ndcg={N[:,2].mean():.4f}")
    for k in out:
        R = out[k].mean(0)
        print(f"  {k:10s} r={R.mean():.4f} ndcg={nd[k].mean():.4f} | vs fixed {fmt(*boot(R, fixed))} | vs hybrid {fmt(*boot(R, hyb))}"
              + ("" if k == "fusion" else f" | vs fusion {fmt(*boot(R, out['fusion'].mean(0)))}"))
    # ---- fit on full train
    j = RM.mean(0).argmax(); a = A[j]
    G2 = np.stack([RM[:, j], rb], 1)
    mdl = make_model("ridge").fit(Xa, G2[:, 1] - G2[:, 0])
    sc, rg = mdl.named_steps["standardscaler"], mdl.named_steps["ridge"]
    cands = np.unique(np.quantile(peak, np.linspace(0.3, 1.0, 36)))
    tau = cands[int(np.argmax([np.where(peak > x, G2[:, 1], G2[:, 0]).mean() for x in cands]))]
    print(f"  FULL-TRAIN: alpha(BM25 weight)={a}; b_peak tau={tau:.4f} (stop share {(peak > tau).mean():.2f});"
          f" ridge intercept {rg.intercept_:+.4f}, std-coefs: " + ", ".join(f"{f}={w:+.4f}" for f, w in zip(BM25_SIDE, rg.coef_)))
