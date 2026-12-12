"""Reproduce the project's BM25-first cascade (alpha, tau) on TRAIN and save the per-query stop mask.

Uses arr.fusion.choose_params with a minimal env whose cached fusion_{ds}_train.npz matches.
"""
import json
from types import SimpleNamespace

import numpy as np

from common import CACHE, DS
from arr import fusion

out = {}
for name in ("scifact", "fiqa", "pydocs"):
    ds = DS(name)
    env = SimpleNamespace(name=name, train=ds.table, Vtr=None, ds=None, retriever=None)
    alpha, tau = fusion.choose_params(env)
    f = fusion.fusion_runs(env, "train")
    j = int(np.where(fusion.ALPHAS == alpha)[0][0])
    r, nd, lat, stop = fusion._stop_reward(ds.table, f, j, 0.05, tau)
    _, ndz, latz, _ = fusion._stop_reward(ds.table, f, j, 0.05, np.inf)
    out[name] = {"alpha": alpha, "tau": tau, "stop_share": float(stop.mean()), "cascade_ndcg": float(nd.mean()),
                 "cascade_lat": float(lat.mean()), "zf_ndcg": float(ndz.mean()), "zf_lat": float(latz.mean()),
                 "t_embed_mean": float(ds.table["t_embed"].mean())}
    np.save(CACHE / f"stop_{name}.npy", stop)
    np.save(CACHE / f"peak_{name}.npy", f["peak"])
    print(name, out[name])
(CACHE / "cascade_params.json").write_text(json.dumps(out, indent=1))
