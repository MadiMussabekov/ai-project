"""Idea 4: better BM25-first stop rules. Stop = return BM25 list, skip embedding+dense+fusion.
Stop rules (all chosen inside each training fold, 5-fold x 3 seeds):
  cur    : b_peak > tau (current system), tau over train-fold quantiles
  single : best single BM25-side feature, direction and threshold chosen on the training fold
  logit  : L2 logistic regression on BM25-side features predicting "stopping does not lose reward",
           probability threshold chosen by inner 5-fold OOF on the training fold
  gbm    : same with gradient boosting classifier
Continue branch = current z-fusion (alpha = system value) unless --system file given."""
import sys, time, json, numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from common import *
from arr.retrieval import _QUERY_IDENT


def feats(d, Sb, cm, W, idf, flags=(1, 1, 1)):
    """BM25-side features per query + CPU time per query (ms)."""
    voc = cm["uni"]["vocab"]
    titles = [t.lower() for t in d.ds.titles]
    rows, tms = [], []
    TFall = (cm["uni"]["t"] + cm["uni"]["b"]).tocsr()
    colmax = np.asarray(W.max(axis=0).todense()).ravel()
    Tt = cm["uni"]["t"].tocsr()
    for i, q in enumerate(d.queries):
        t0 = time.perf_counter()
        s = Sb[i]
        u, _ = tok(q, *flags)
        ids = [voc[t] for t in u if t in voc]
        uniq = list(set(ids))
        top = top_k(s, 10)
        ts = s[top]
        t1 = ts[0] + 1e-9
        f = {}
        f["b_peak"] = (ts[0] - ts.mean()) / t1
        f["b_margin"] = (ts[0] - ts[1]) / t1
        f["b_m3"] = (ts[0] - ts[2]) / t1
        f["b_log_top1"] = np.log1p(ts[0])
        f["b_top1_per_term"] = ts[0] / max(1, len(ids))
        f["b_top1_over_maxposs"] = ts[0] / (colmax[ids].sum() + 1e-9) if ids else 0.0
        f["n_terms"] = np.log1p(len(u))
        f["oov"] = 1 - len(ids) / max(1, len(u))
        iv = idf[uniq] if uniq else np.zeros(1)
        f["mean_idf"], f["max_idf"], f["sum_idf"] = iv.mean(), iv.max(), iv.sum()
        # coverage: share of (idf-weighted) unique query terms present in top-1 doc / its title
        row = TFall[top[0]]
        present = set(row.indices)
        f["cov1"] = (sum(idf[j] for j in uniq if j in present) / (iv.sum() + 1e-9)) if uniq else 0.0
        trow = set(Tt[top[0]].indices)
        f["tcov1"] = (sum(idf[j] for j in uniq if j in trow) / (iv.sum() + 1e-9)) if uniq else 0.0
        row2 = TFall[top[1]]; p2 = set(row2.indices)
        f["cov_gap"] = f["cov1"] - ((sum(idf[j] for j in uniq if j in p2) / (iv.sum() + 1e-9)) if uniq else 0.0)
        idents = _QUERY_IDENT.findall(q.lower())
        f["has_ident"] = float(bool(idents))
        f["ident_title1"] = float(any(x in titles[top[0]] for x in idents)) if idents else 0.0
        f["ident_title10"] = sum(any(x in titles[k] for x in idents) for k in top) / 10 if idents else 0.0
        tms.append((time.perf_counter() - t0) * 1000)
        rows.append(f)
    import pandas as pd
    return pd.DataFrame(rows), np.array(tms)


def thr_cands(x):
    return np.unique(np.quantile(x, np.linspace(0.0, 1.0, 41)))


def fit_single(X, gain, names):
    best = (0.0, None)   # (mean gain over train, rule); default never stop
    for j in range(X.shape[1]):
        for sgn in (1, -1):
            x = sgn * X[:, j]
            for t in thr_cands(x):
                v = np.where(x > t, gain, 0).mean()
                if v > best[0]:
                    best = (v, (j, sgn, t))
    return best[1]


def apply_single(rule, X):
    if rule is None:
        return np.zeros(len(X), bool)
    j, sgn, t = rule
    return sgn * X[:, j] > t


def make_clf(kind):
    if kind == "logit":
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=3000))
    return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=150, min_samples_leaf=20,
                                          l2_regularization=1.0, random_state=0)


def fit_clf(kind, X, gain, seed):
    """returns (model, prob threshold). Label: stopping does not lose reward. Weighted by |gain|."""
    y = (gain > 0).astype(int)
    if y.min() == y.max():
        return None, None
    w = np.abs(gain) + 1e-3
    thr_grid = np.linspace(0.3, 0.95, 14)
    oof = np.zeros(len(X))
    for te in folds(len(X), 100 + seed):
        tr = np.setdiff1d(np.arange(len(X)), te)
        if y[tr].min() == y[tr].max():
            oof[te] = y[tr].mean(); continue
        m = make_clf(kind)
        m.fit(X[tr], y[tr], **({"logisticregression__sample_weight": w[tr]} if kind == "logit" else {"sample_weight": w[tr]}))
        oof[te] = m.predict_proba(X[te])[:, 1]
    vals = [np.where(oof > t, gain, 0).mean() for t in thr_grid]
    t = thr_grid[int(np.argmax(vals))] if max(vals) > 0 else 2.0
    m = make_clf(kind)
    m.fit(X, y, **({"logisticregression__sample_weight": w} if kind == "logit" else {"sample_weight": w}))
    return m, t


def cascade_cv(X, names, gain, method, seeds=SEEDS):
    """per question stop decision (mean over seeds of realised gain) and stop share."""
    n = len(X); G = np.zeros((len(seeds), n)); S = np.zeros((len(seeds), n))
    jp = names.index("b_peak")
    for si, sd in enumerate(seeds):
        for te in folds(n, sd):
            tr = np.setdiff1d(np.arange(n), te)
            if method == "cur":
                c = np.append(np.unique(np.quantile(X[tr, jp], np.linspace(0.3, 1.0, 36))), np.inf)
                v = [np.where(X[tr, jp] > t, gain[tr], 0).mean() for t in c]
                stop = X[te, jp] > c[int(np.argmax(v))]
            elif method == "single":
                stop = apply_single(fit_single(X[tr], gain[tr], names), X[te])
            else:
                m, t = fit_clf(method, X[tr], gain[tr], sd)
                stop = np.zeros(len(te), bool) if m is None else m.predict_proba(X[te])[:, 1] > t
            G[si, te] = np.where(stop, gain[te], 0); S[si, te] = stop
    return G.mean(0), S.mean()


def run(d, Sb, cm, W, idf, nd_bm25, nd_cont, lat_bm25, lat_cont, label, ref_reward=None, ref_cur=None):
    F, ftm = feats(d, Sb, cm, W, idf)
    names = list(F.columns); X = F.to_numpy(float)
    lat_b = lat_bm25 + ftm
    r_stop = reward(nd_bm25, lat_b)
    r_cont = reward(nd_cont, lat_cont + ftm)
    gain = r_stop - r_cont
    base_r = reward(nd_cont, lat_cont)      # no cascade, no feature cost
    out = {}
    print(f"\n== {d.name} [{label}]  continue-branch reward={base_r.mean():.4f} ndcg={nd_cont.mean():.4f} lat={lat_cont.mean():.2f}ms | "
          f"bm25 ndcg={nd_bm25.mean():.4f} | oracle-stop reward={np.maximum(r_stop, r_cont).mean():.4f}  feat ms={ftm.mean():.3f}")
    for method in ("cur", "single", "logit", "gbm"):
        g, share = cascade_cv(X, names, gain, method)
        rr = r_cont + g
        # ndcg/lat of the cascade per question
        ndc = nd_cont + np.where(g != 0, 0, 0)  # placeholder (not used)
        out[method] = rr
        s = f"{method:7s} reward={rr.mean():.4f} stop={share:.2f}  vs no-cascade {fmt(boot(rr, base_r))}"
        if ref_reward is not None:
            s += f"  vs CURRENT z-fusion {fmt(boot(rr, ref_reward))}"
        if ref_cur is not None:
            s += f"  vs CURRENT cascade {fmt(boot(rr, ref_cur))}"
        print(s)
    return out, F


if __name__ == "__main__":
    for name in DS:
        d = Data(name)
        cm = counts(d)
        W, idf = bm25_weights(cm["uni"])
        Sb = bm25_scores(query_matrix(d, cm), W)
        j = int(np.where(ALPHAS == CUR_ALPHA[name])[0][0])
        nd_z = d.repo_ndcg[:, j]
        out, F = run(d, Sb, cm, W.tocsc(), idf, d.bm25_ndcg_repo, nd_z, d.t_bm25, d.lat_z, "current BM25 + current z-fusion",
                     ref_reward=reward(nd_z, d.lat_z))
        np.save(CACHE / f"s4_cur_cascade_{name}.npy", out["cur"])
