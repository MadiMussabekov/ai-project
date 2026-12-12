"""H2: weighted fusion. (1) global config chosen by CV on train vs repo hybrid,
(2) oracle per-query weight headroom, (3) learned per-query weight."""
import itertools, pickle
import numpy as np
from lib import *

W = np.round(np.linspace(0, 1, 11), 2)
CONFIGS = ([("rrf", w, k, b) for w in W for k in (10, 30, 60, 100) for b in (0, 0.01, 0.03)] +
           [("cc_mm", a, 0, b) for a in W for b in (0, 0.05, 0.1, 0.2)] +
           [("cc_z", a, 0, b) for a in W for b in (0, 0.3, 0.6, 1.2)])


def score(r, cfg):
    fam, w, k, b = cfg
    if fam == "rrf":
        return rrf_scores(r, w, k, b)
    return cc_scores(r, w, "mm" if fam == "cc_mm" else "z", b)


out = {}
for name in DS:
    c = load(name)
    t, N, L, G = tables(c)
    n = len(t)
    M = np.array([[ndcg_from_scores(r, score(r, cfg)) for cfg in CONFIGS] for r in c["rows"]])
    out[name] = M
    hyb_ms = L[:, 2]
    RM = M - LAM * hyb_ms[:, None] / 100           # every fusion costs ~hybrid latency
    fixed = fixed_cv(G)
    hyb = G[:, 2]
    # (1) global config chosen per training fold
    R = np.zeros((3, n)); picks = []
    for si, sd in enumerate(SEEDS):
        for te in folds(n, sd):
            tr = np.setdiff1d(np.arange(n), te)
            j = RM[tr].mean(0).argmax(); picks.append(CONFIGS[j])
            R[si, te] = RM[te, j]
    Rg = R.mean(0)
    full_best = CONFIGS[RM.mean(0).argmax()]
    print(f"\n=== {name} (n={n}) best fixed (CV) reward {fixed.mean():.4f}; hybrid {hyb.mean():.4f} ndcg {N[:,2].mean():.4f}")
    print(f"global fusion CV reward {Rg.mean():.4f}  vs fixed {fmt(*boot(Rg, fixed))}  vs hybrid {fmt(*boot(Rg, hyb))}")
    from collections import Counter
    print("  fold picks:", Counter(picks).most_common(4), " fit-on-all-train:", full_best)
    # top families on full train (descriptive)
    for fam in ("rrf", "cc_mm", "cc_z"):
        idx = [i for i, cf in enumerate(CONFIGS) if cf[0] == fam]
        j = idx[int(M[:, idx].mean(0).argmax())]
        print(f"  best {fam}: {CONFIGS[j]} ndcg {M[:, j].mean():.4f}")
    # (2) per-query oracle headroom over weight w (other params fixed at the global pick)
    fam, _, k, b = full_best
    idx = [i for i, cf in enumerate(CONFIGS) if cf[0] == fam and cf[2] == k and cf[3] == b]
    jg = CONFIGS.index(full_best)
    print(f"  oracle per-query w ({fam},k={k},b={b}) ndcg {M[:, idx].max(1).mean():.4f} vs global {M[:, jg].mean():.4f};"
          f" oracle over 3 base lists {N.max(1).mean():.4f}; share q where some w beats global: {(M[:, idx].max(1) > M[:, jg] + 1e-9).mean():.3f}")
    # (3) learned per-query weight: choose among 5 weights of that family
    wsel = [0.0, 0.2, 0.5, 0.8, 1.0]
    cols = [CONFIGS.index((fam, w, k, b)) for w in wsel]
    if jg not in cols:
        cols.append(jg)
    X = pd.read_pickle(OUT / f"feats_{name}.pkl").to_numpy()
    Gs = RM[:, cols] - LAM * 0.3 / 100           # + feature overhead
    for kind in ("ridge", "gbm", "logit"):
        d = cols.index(jg)
        Rl, C = route_cv(X, Gs, kind, default=d)
        print(f"  learned w [{kind}] reward {Rl.mean():.4f} vs global-CV {fmt(*boot(Rl, Rg))} vs fixed {fmt(*boot(Rl, fixed))}"
              f"  share non-default {(C != d).mean():.2f}")
with open(OUT / "fusion_matrix.pkl", "wb") as f:
    pickle.dump(dict(configs=CONFIGS, M=out), f)
