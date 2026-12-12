"""Summarise s1 caches (works on whichever datasets are finished)."""
import numpy as np
from common import *
for name in DS:
    p = CACHE / f"s1_{name}.npz"
    if not p.exists():
        continue
    z_ = np.load(p, allow_pickle=True); Gb, Gf, cfgs = z_["Gb"], z_["Gf"], [tuple(c) for c in z_["cfgs"]]
    nq = len(Gb)
    base = cfgs.index(("base", 0.9, 0.4, 1, 0.0))
    ref_b, ref_z = Gb[:, base], fixed_cv(Gf[:, base])
    print(f"\n== {name}: current BM25 alone={ref_b.mean():.4f}  current z-fusion CV={ref_z.mean():.4f}")
    sets = {
        "k1,b only": lambda c: c[0] == "base" and c[3] == 1 and c[4] == 0,
        "k1,b,title wt": lambda c: c[0] == "base" and c[4] == 0,
        "k1,b,title,bigram": lambda c: c[0] == "base",
        "nostem grid": lambda c: c[0] == "nostem",
        "nowhole grid": lambda c: c[0] == "nowhole",
        "nosplit grid": lambda c: c[0] == "nosplit",
        "everything": lambda c: True,
    }
    for lab, f in sets.items():
        idx = [k for k, c in enumerate(cfgs) if f(c)]
        rb, chb = fixed_cv(Gb[:, idx], return_choice=True)
        rf, chf = fixed_cv(Gf[:, idx].reshape(nq, -1), return_choice=True)
        jb = idx[int(Gb[:, idx].mean(0).argmax())]
        jf = np.unravel_index(Gf[:, idx].mean(0).argmax(), (len(idx), len(ALPHAS)))
        print(f"{lab:20s} BM25 CV={rb.mean():.4f} {fmt(boot(rb, ref_b))} best {cfgs[jb]} | "
              f"fused CV={rf.mean():.4f} {fmt(boot(rf, ref_z))} best {cfgs[idx[jf[0]]]} a={ALPHAS[jf[1]]} ({Gf[:, idx[jf[0]], jf[1]].mean():.4f})")
