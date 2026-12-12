"""Shared helpers: load caches, fusion variants, nDCG over candidates,
post-retrieval features, CV + bootstrap. TRAIN data only."""
import sys, pickle
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
OUT = ROOT / "data" / "cache" / "analysis"
OUT.mkdir(parents=True, exist_ok=True)
LAM = 0.05
DS = ["scifact", "fiqa", "pydocs"]
SEEDS = [0, 1, 2]
BIG = 10**9
LOG2 = 1.0 / np.log2(np.arange(2, 12))


def load(name):
    with open(OUT / f"cache_{name}.pkl", "rb") as f:
        c = pickle.load(f)
    for r in c["rows"]:
        # insertion order of the repo's RRF dict: BM25 list first, then dense-only docs
        key = np.where(r["rank_b"] < BIG, r["rank_b"], 100 + r["rank_d"])
        o = np.argsort(key, kind="stable")
        for k in ("cand", "sb", "sd", "rank_b", "rank_d", "boost", "gain"):
            r[k] = r[k][o]
    return c


def ndcg_from_scores(r, s):
    o = np.argsort(-s, kind="stable")[:10]
    return float((r["gain"][o] * LOG2[: len(o)]).sum() / r["idcg"]) if r["idcg"] > 0 else 0.0


def rrf_scores(r, w=0.5, k=60, boost=0.01):
    """weighted RRF; w = weight of BM25 (w=0.5 & x2 == repo RRF up to scale)."""
    fb = np.where(r["rank_b"] < BIG, 1.0 / (k + r["rank_b"] + 1), 0.0)
    fd = np.where(r["rank_d"] < BIG, 1.0 / (k + r["rank_d"] + 1), 0.0)
    return 2 * (w * fb + (1 - w) * fd) + boost * r["boost"]


def _mm(x):
    lo, hi = x.min(), x.max()
    return (x - lo) / (hi - lo + 1e-12)


def _z(x):
    return (x - x.mean()) / (x.std() + 1e-12)


def cc_scores(r, a=0.5, norm="mm", boost=0.0):
    """convex combination of normalised scores over the candidate union; a = BM25 weight."""
    f = _mm if norm == "mm" else _z
    return a * f(r["sb"]) + (1 - a) * f(r["sd"]) + boost * r["boost"]


def base_actions(r):
    """nDCG of the bm25 / dense / hybrid lists recomputed from the cache."""
    return [ndcg_from_scores(r, np.where(r["rank_b"] < BIG, -r["rank_b"], -BIG).astype(float)),
            ndcg_from_scores(r, np.where(r["rank_d"] < BIG, -r["rank_d"], -BIG).astype(float)),
            ndcg_from_scores(r, rrf_scores(r))]


# ------------------------------------------------------------- features
def rbo(a, b, p=0.9, depth=10):
    s, sa, sb = 0.0, set(), set()
    for d in range(depth):
        sa.add(a[d]); sb.add(b[d])
        s += p ** d * len(sa & sb) / (d + 1)
    return (1 - p) * s


def post_features(r, query, bm25=None):
    """Features available after BM25 + dense retrieval (both lists)."""
    st = r["stats"]
    bt, dt = r["bm25_top"], r["dense_top"]
    sb_top = np.sort(r["sb"])[::-1][:100]
    sd_top = np.sort(r["sd"])[::-1][:100]
    # BM25 top-k scores sorted from cand (bm25 top-100 all in cand)
    b10, d10 = sb_top[:10], sd_top[:10]
    f = {}
    for k in (1, 3, 5, 10):
        f[f"ov{k}"] = len(set(bt[:k]) & set(dt[:k])) / k
    f["jac100"] = len(set(bt) & set(dt)) / len(set(bt) | set(dt))
    f["rbo"] = rbo(bt, dt)
    rd_of_b1 = r["rank_d"][r["rank_b"] == 0]
    rb_of_d1 = r["rank_b"][r["rank_d"] == 0]
    f["log_rd_b1"] = np.log1p(min(rd_of_b1[0], 200)) if len(rd_of_b1) else np.log1p(200)
    f["log_rb_d1"] = np.log1p(min(rb_of_d1[0], 200)) if len(rb_of_d1) else np.log1p(200)
    # BM25 confidence
    t1 = b10[0]
    f["b_log_top1"] = np.log1p(t1)
    f["b_top1_per_term"] = t1 / max(1, st["n_terms"])
    f["b_margin"] = (b10[0] - b10[1]) / (t1 + 1e-9)
    f["b_peak"] = (t1 - b10.mean()) / (t1 + 1e-9)
    f["b_std10"] = b10.std() / (t1 + 1e-9)
    f["b_nqc"] = sb_top.std() / (abs(st["b_mean"]) + 1e-9)
    f["b_z1"] = (t1 - st["b_mean"]) / (st["b_std"] + 1e-9)
    f["b_nz"] = st["b_nz"]
    f["n_terms"] = np.log1p(st["n_terms"])
    # dense confidence
    f["d_top1"] = d10[0]
    f["d_margin"] = d10[0] - d10[1]
    f["d_peak"] = d10[0] - d10.mean()
    f["d_std10"] = d10.std()
    f["d_z1"] = (d10[0] - st["d_mean"]) / (st["d_std"] + 1e-9)
    f["d_nqc"] = sd_top.std() / (abs(st["d_mean"]) + 1e-9)
    f["d_gap10_100"] = d10.mean() - sd_top.mean()
    # cross-agreement: how good are BM25's docs in dense space and vice versa
    inb = r["rank_b"] < 10
    ind = r["rank_d"] < 10
    f["x_dense_of_b10"] = r["sd"][inb].mean() - r["sd"][ind].mean()       # <=0
    f["x_bm25_of_d10"] = (r["sb"][ind].mean() - r["sb"][inb].mean()) / (t1 + 1e-9)  # <=0
    f["boost_any"] = float(r["boost"].any())
    f["boost_b10"] = r["boost"][inb].sum()
    f["boost_d10"] = r["boost"][ind].sum()
    f["log_words"] = np.log1p(len(query.split()))
    if bm25 is not None:
        from arr.features import idf_features
        f.update(idf_features(query, bm25))
    return f


BM25_SIDE = ["b_log_top1", "b_top1_per_term", "b_margin", "b_peak", "b_std10", "b_nqc", "b_z1",
             "b_nz", "n_terms", "log_words", "boost_b10", "mean_idf", "max_idf", "min_idf", "oov_share"]


def feature_frame(c, bm25=None):
    return pd.DataFrame([post_features(r, q, bm25) for r, q in zip(c["rows"], c["table"]["query"])])


# ------------------------------------------------------------- CV / stats
def folds(n, seed, k=5):
    rng = np.random.default_rng(seed)
    p = rng.permutation(n)
    return [p[i::k] for i in range(k)]


def boot(a, b, n_boot=10000, seed=0):
    rng = np.random.default_rng(seed)
    d = np.asarray(a) - np.asarray(b)
    bs = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(1)
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def fmt(m, lo, hi):
    return f"{m:+.4f} [{lo:+.4f},{hi:+.4f}]"


# ------------------------------------------------------------- generic router
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def make_model(kind):
    if kind == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    if kind == "gbm":
        return HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=150,
                                             min_samples_leaf=20, l2_regularization=1.0, random_state=0)
    raise ValueError(kind)


def _fit_predict(kind, Xtr, Gtr, Xte, default):
    """Predict gain of every column over `default` (tie-aware: regress differences).
    kind 'logit': classifier on questions with a unique winner, weighted by gap,
    returns P(col) - P(default) as score."""
    K = Gtr.shape[1]
    P = np.zeros((len(Xte), K))
    if kind == "logit":
        srt = np.sort(Gtr, 1)
        gap = srt[:, -1] - srt[:, -2]
        m = gap > 1e-6
        y = Gtr[m].argmax(1)
        if len(np.unique(y)) < 2:
            return P
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))
        clf.fit(Xtr[m], y, logisticregression__sample_weight=gap[m] / gap[m].mean())
        pr = np.zeros((len(Xte), K))
        pr[:, clf.classes_] = clf.predict_proba(Xte)
        return pr - pr[:, [default]]
    for a in range(K):
        if a == default:
            continue
        mdl = make_model(kind).fit(Xtr, Gtr[:, a] - Gtr[:, default])
        P[:, a] = mdl.predict(Xte)
    return P


def _choose(P, default, margin):
    ch = P.argmax(1)
    ch[P.max(1) <= margin] = default
    return ch


MARGINS = {"ridge": [0, .005, .01, .02, .04], "gbm": [0, .005, .01, .02, .04], "logit": [0, .05, .1, .2, .3]}


def route_cv(X, G, kind, seeds=SEEDS, default=None, tune_margin=True, return_scores=False):
    """5-fold CV x seeds. default column = best train-fold mean if None.
    Margin chosen on inner 5-fold OOF predictions within the training fold.
    Returns per-question reward averaged over seeds and choice matrix [seeds, n]."""
    X = np.asarray(X, float); n, K = G.shape
    R = np.zeros((len(seeds), n)); C = np.zeros((len(seeds), n), int); S = np.zeros((len(seeds), n, K))
    for si, sd in enumerate(seeds):
        for te in folds(n, sd):
            tr = np.setdiff1d(np.arange(n), te)
            dflt = int(G[tr].mean(0).argmax()) if default is None else default
            margin = 0.0
            if tune_margin:
                oof = np.zeros((len(tr), K))
                for ite in folds(len(tr), 100 + sd):
                    itr = np.setdiff1d(np.arange(len(tr)), ite)
                    oof[ite] = _fit_predict(kind, X[tr][itr], G[tr][itr], X[tr][ite], dflt)
                vals = [G[tr][np.arange(len(tr)), _choose(oof, dflt, m)].mean() for m in MARGINS[kind]]
                margin = MARGINS[kind][int(np.argmax(vals))]
            P = _fit_predict(kind, X[tr], G[tr], X[te], dflt)
            ch = _choose(P, dflt, margin)
            C[si, te] = ch; R[si, te] = G[te, ch]; S[si, te] = P
    if return_scores:
        return R.mean(0), C, S
    return R.mean(0), C


def fixed_cv(G, seeds=SEEDS):
    """Best fixed column chosen on each training fold."""
    n = len(G); R = np.zeros((len(seeds), n))
    for si, sd in enumerate(seeds):
        for te in folds(n, sd):
            tr = np.setdiff1d(np.arange(n), te)
            R[si, te] = G[te, G[tr].mean(0).argmax()]
    return R.mean(0)


def tables(c):
    t = c["table"]
    N = t[["bm25_ndcg", "dense_ndcg", "hybrid_ndcg"]].to_numpy()
    L = t[["bm25_ms", "dense_ms", "hybrid_ms"]].to_numpy()
    return t, N, L, N - LAM * L / 100
