"""H2 robustness: normalisation scope for z-score interpolation, alpha curve, boost, depth."""
import numpy as np
from lib import *

def zs(x, mu, sd):
    return (x - mu) / (sd + 1e-12)

VARIANTS = {
    "z_union": lambda r, a: a * zs(r["sb"], r["sb"].mean(), r["sb"].std()) + (1 - a) * zs(r["sd"], r["sd"].mean(), r["sd"].std()),
    "z_corpus": lambda r, a: a * zs(r["sb"], r["stats"]["b_mean"], r["stats"]["b_std"]) + (1 - a) * zs(r["sd"], r["stats"]["d_mean"], r["stats"]["d_std"]),
    # z of each list over its own top-100, docs missing from a list get that list's 100th score
    "z_lists": None,
    "mm_union": lambda r, a: cc_scores(r, a, "mm"),
}

def z_lists(r, a):
    inb, ind = r["rank_b"] < BIG, r["rank_d"] < BIG
    b = np.where(inb, r["sb"], r["sb"][inb].min()); d = np.where(ind, r["sd"], r["sd"][ind].min())
    return a * zs(b, r["sb"][inb].mean(), r["sb"][inb].std()) + (1 - a) * zs(d, r["sd"][ind].mean(), r["sd"][ind].std())
VARIANTS["z_lists"] = z_lists

A = np.round(np.arange(0, 1.01, 0.05), 2)
allv = {}
for name in DS:
    c = load(name); t, N, L, G = tables(c)
    print(f"\n=== {name}: hybrid ndcg {N[:,2].mean():.4f}, dense {N[:,1].mean():.4f}, bm25 {N[:,0].mean():.4f}")
    for v, f in VARIANTS.items():
        M = np.array([[ndcg_from_scores(r, f(r, a)) for a in A] for r in c["rows"]])
        allv[(name, v)] = M
        m = M.mean(0)
        print(f"  {v:9s} best a={A[m.argmax()]:.2f} ndcg {m.max():.4f} | a=.2 {m[4]:.4f} a=.3 {m[6]:.4f} a=.4 {m[8]:.4f} a=.5 {m[10]:.4f}")
    # boost on top of z_union for identifier queries
    for bst in (0.0, 0.1, 0.3):
        s = np.mean([ndcg_from_scores(r, VARIANTS["z_union"](r, 0.3) + bst * r["boost"]) for r in c["rows"]])
        print(f"  z_union a=.3 boost {bst}: {s:.4f}")

# one alpha for all datasets, chosen by leave-one-dataset-out (macro avg of ndcg)
print("\nLeave-one-dataset-out alpha (z_union):")
for held in DS:
    other = [d for d in DS if d != held]
    m = np.mean([allv[(d, "z_union")].mean(0) for d in other], 0)
    a = m.argmax()
    c = load(held); t, N, L, G = tables(c)
    Mh = allv[(held, "z_union")][:, a]
    print(f"  held {held}: alpha={A[a]:.2f} ndcg {Mh.mean():.4f} vs hybrid {fmt(*boot(Mh, N[:, 2]))}")
