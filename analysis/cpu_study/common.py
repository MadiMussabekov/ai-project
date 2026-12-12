"""Shared helpers for CPU-only retrieval experiments. TRAIN split only.

Never reads *_test* files. Run with cwd = project folder.
"""
import sys, re, time, pickle
from functools import lru_cache
from pathlib import Path
import numpy as np, pandas as pd, scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from arr.data import load_dataset  # noqa: E402
from arr.retrieval import _STOP, _TOKEN, tokenize as repo_tokenize, top_k  # noqa: E402
import snowballstemmer  # noqa: E402

HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache"
CACHE.mkdir(exist_ok=True)
DS = ["scifact", "fiqa", "pydocs"]
LAM = 0.05
SEEDS = [0, 1, 2]
ALPHAS = np.round(np.arange(0, 1.0001, 0.05), 2)
LOG2 = 1.0 / np.log2(np.arange(2, 12))
CUR_ALPHA = {"scifact": 0.35, "fiqa": 0.25, "pydocs": 0.35}
CUR_TAU = {"scifact": 0.4470929503440857, "fiqa": 0.5592780113220215, "pydocs": 0.3822415053844452}

_stem = snowballstemmer.stemmer("english")


@lru_cache(maxsize=None)
def stem(w):
    return _stem.stemWord(w)


def tok(text, do_stem=True, split=True, whole=True):
    """Returns (unigrams, bigrams). Unigrams with defaults == repo tokenize().
    Bigrams = consecutive (stemmed, non-stop) word parts, incl. identifier parts."""
    uni, parts_all = [], []
    for t in _TOKEN.findall(text.lower()):
        if "." in t or "_" in t:
            if whole:
                uni.append(t)
            parts = re.split(r"[._]", t) if split else [t]
        else:
            parts = [t]
        ps = [(stem(p) if do_stem else p) for p in parts if p and p not in _STOP]
        uni.extend(ps)
        parts_all.extend(ps)
    bi = [a + " " + b for a, b in zip(parts_all, parts_all[1:])]
    return uni, bi


class Data:
    def __init__(self, name):
        self.name = name
        self.ds = ds = load_dataset(name)
        tab = pd.read_csv(ROOT / f"data/cache/oracle_{name}_train.csv", dtype={"qid": str})
        V = np.load(ROOT / f"data/cache/qvecs_{name}_train.npy")
        keep = tab["qid"].isin(set(ds.qrels["train"])).to_numpy()
        self.tab = tab[keep].reset_index(drop=True)
        self.V = V[keep].astype(np.float32)
        self.D = np.load(ROOT / f"data/cache/{name}_nomic-embed-text_docs.npy").astype(np.float32)
        self.queries = list(self.tab["query"])
        id2i = {d: i for i, d in enumerate(ds.doc_ids)}
        self.rels = [{id2i[d]: g for d, g in ds.qrels["train"][q].items() if d in id2i} for q in self.tab["qid"]]
        self.idcg = np.array([(np.sort(list(r.values()))[::-1][:10] * LOG2[:min(10, len(r))]).sum() for r in self.rels])
        self.nq, self.nd = len(self.tab), len(ds.doc_ids)
        # z-fusion latency of the current system (ms): oracle stage timings + measured fuse time
        f = np.load(ROOT / f"data/cache/fusion_{name}_train.npz", allow_pickle=True)
        fq = dict(zip(f["qid"].astype(str), range(len(f["qid"]))))
        idx = np.array([fq[q] for q in self.tab["qid"]])
        j = int(np.where(ALPHAS == CUR_ALPHA[name])[0][0])
        self.repo_ndcg = f["ndcg"][idx]           # nq x 21, repo's own z-fusion nDCG per alpha
        self.repo_peak = f["peak"][idx]
        self.fuse_ms = f["fuse_ms"][idx, j]
        t = self.tab
        self.t_bm25, self.t_embed, self.t_dense = (t["t_bm25"].to_numpy(), t["t_embed"].to_numpy(), t["t_dense"].to_numpy())
        self.lat_z = self.t_bm25 + self.t_embed + self.t_dense + self.fuse_ms
        self.bm25_ndcg_repo = t["bm25_ndcg"].to_numpy()

    # ---- gains over a sorted candidate array
    def gains(self, i, cand):
        g = np.zeros(len(cand))
        for d, gn in self.rels[i].items():
            p = np.searchsorted(cand, d)
            if p < len(cand) and cand[p] == d:
                g[p] = gn
        return g

    def ndcg_rows(self, i, F, g):
        """F: (m x C) fused scores over cand, g: gains over cand -> m nDCGs."""
        if self.idcg[i] == 0:
            return np.zeros(len(F))
        o = np.argsort(-F, axis=1, kind="stable")[:, :10]
        return (g[o] * LOG2[: o.shape[1]]).sum(1) / self.idcg[i]

    def ndcg_full(self, i, s):
        o = top_k(s, 10)
        return sum(self.rels[i].get(int(d), 0) * LOG2[k] for k, d in enumerate(o)) / self.idcg[i] if self.idcg[i] else 0.0

    def dense_scores(self):
        if not hasattr(self, "_Sd"):
            self._Sd = self.V @ self.D.T
        return self._Sd


# ------------------------------------------------------------------ BM25 counts
def counts(data, do_stem=True, split=True, whole=True):
    """Title/body unigram + bigram count matrices for the corpus. Cached."""
    key = f"{data.name}_s{int(do_stem)}{int(split)}{int(whole)}"
    p = CACHE / f"counts_{key}.pkl"
    if p.exists():
        return pickle.load(open(p, "rb"))
    ds = data.ds
    out = {}
    for kind in ("uni", "bi"):
        out[kind] = {"vocab": {}}
    mats = {}
    rc = {(k, f): ([], [], []) for k in ("uni", "bi") for f in ("t", "b")}
    lens = {(k, f): np.zeros(data.nd, np.float32) for k in ("uni", "bi") for f in ("t", "b")}
    for i in range(data.nd):
        for f, txt in (("t", ds.titles[i]), ("b", ds.texts[i])):
            u, b = tok(txt, do_stem, split, whole)
            for kind, toks in (("uni", u), ("bi", b)):
                voc = out[kind]["vocab"]
                c = {}
                for t in toks:
                    j = voc.setdefault(t, len(voc))
                    c[j] = c.get(j, 0) + 1
                r, cc, v = rc[(kind, f)]
                r.extend([i] * len(c)); cc.extend(c.keys()); v.extend(c.values())
                lens[(kind, f)][i] = len(toks)
    for kind in ("uni", "bi"):
        nv = len(out[kind]["vocab"])
        for f in ("t", "b"):
            r, cc, v = rc[(kind, f)]
            out[kind][f] = sp.csr_matrix((np.asarray(v, np.float32), (r, cc)), shape=(data.nd, nv))
            out[kind]["L" + f] = lens[(kind, f)]
    pickle.dump(out, open(p, "wb"))
    return out


def bm25_weights(cm, k1=0.9, b=0.4, wt=1.0):
    """BM25F-lite: tf = wt*tf_title + tf_body, length likewise (wt=1 == repo)."""
    TF = (wt * cm["t"] + cm["b"]).tocoo()
    L = wt * cm["Lt"] + cm["Lb"]
    nd = TF.shape[0]
    df = np.bincount(TF.col, minlength=TF.shape[1]).astype(np.float32)
    idf = np.log(1 + (nd - df + 0.5) / (df + 0.5)).astype(np.float32)
    avg = float(L.mean()) or 1.0
    norm = k1 * (1 - b + b * L / avg)
    w = TF.data * (k1 + 1) / (TF.data + norm[TF.row]) * idf[TF.col]
    return sp.csr_matrix((w.astype(np.float32), (TF.row, TF.col)), shape=TF.shape), idf


def query_matrix(data, cm, kind="uni", do_stem=True, split=True, whole=True):
    voc = cm[kind]["vocab"]
    r, c, v = [], [], []
    for i, q in enumerate(data.queries):
        u, b = tok(q, do_stem, split, whole)
        toks = u if kind == "uni" else b
        cnt = {}
        for t in toks:
            if t in voc:
                cnt[voc[t]] = cnt.get(voc[t], 0) + 1
        r.extend([i] * len(cnt)); c.extend(cnt.keys()); v.extend(cnt.values())
    return sp.csr_matrix((np.asarray(v, np.float32), (r, c)), shape=(data.nq, len(voc)))


def bm25_scores(Q, W):
    """dense nq x nd score matrix."""
    return np.asarray((Q @ W.T).todense(), dtype=np.float32)


# ------------------------------------------------------------------ fusion core
def z(x):
    return (x - x.mean()) / (x.std() + 1e-12)


def mm(x):
    lo, hi = x.min(), x.max()
    return (x - lo) / (hi - lo + 1e-12)


def zfusion_grid(data, Sb, Sd, alphas=ALPHAS, depth=100):
    """nq x len(alphas) nDCG of repo-style z-fusion."""
    N = np.zeros((data.nq, len(alphas)))
    A = np.asarray(alphas)[:, None]
    for i in range(data.nq):
        sb, sd = Sb[i], Sd[i]
        cand = np.union1d(top_k(sb, depth), top_k(sd, depth))
        g = data.gains(i, cand)
        F = A * z(sb[cand]) + (1 - A) * z(sd[cand])
        N[i] = data.ndcg_rows(i, F, g)
    return N


# ------------------------------------------------------------------ CV / stats
def folds(n, seed, k=5):
    p = np.random.default_rng(seed).permutation(n)
    return [p[i::k] for i in range(k)]


def fixed_cv(G, seeds=SEEDS, return_choice=False):
    """Column with best train-fold mean, scored on held-out fold. Per-question mean over seeds."""
    n = len(G)
    R = np.zeros((len(seeds), n)); C = []
    for si, s in enumerate(seeds):
        for te in folds(n, s):
            tr = np.setdiff1d(np.arange(n), te)
            j = int(G[tr].mean(0).argmax())
            R[si, te] = G[te, j]; C.append(j)
    return (R.mean(0), C) if return_choice else R.mean(0)


def boot(a, b, n_boot=10000, seed=0):
    rng = np.random.default_rng(seed)
    d = np.asarray(a) - np.asarray(b)
    bs = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(1)
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def fmt(t):
    m, lo, hi = t
    return f"{m:+.4f} [{lo:+.4f},{hi:+.4f}]"


def reward(nd, lat):
    return nd - LAM * lat / 100


def timeit(fn, args_list, reps=1):
    """mean ms per call."""
    for a in args_list[:5]:
        fn(*a)
    t0 = time.perf_counter()
    for _ in range(reps):
        for a in args_list:
            fn(*a)
    return (time.perf_counter() - t0) * 1000 / (reps * len(args_list))
