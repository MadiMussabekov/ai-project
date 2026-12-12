"""Collect all results into one table (results_summary.csv) and print it."""
import glob
import json

import numpy as np

from common import CACHE

rows = []
lat = {}
for f in glob.glob(str(CACHE / "lat_*_scifact.json")):
    r = json.load(open(f))
    lat[r["model"] + ("|ip_" + r["device"] if "device" in r else "")] = r
print("== query embedding latency (warm, 200 SciFact train queries, sequential) ==")
for k, r in sorted(lat.items()):
    print(f"  {k:60s} median {r['median_ms']:.1f}  mean {r['mean_ms']:.1f}  p95 {r['p95_ms']:.1f} ms")
for f in glob.glob(str(CACHE / "pairlat_*.json")):
    r = json.load(open(f))
    print(f"  pair {r['pair']}: seq mean {r['sequential']['mean_ms']:.1f}  concurrent mean {r['concurrent']['mean_ms']:.1f}")
print("== quality ==")
for d in ("scifact", "fiqa", "pydocs"):
    q = json.load(open(CACHE / f"quality_{d}.json"))
    for k, v in q.items():
        print(f"  {d:8s} {k:50s} " + " ".join(f"{a}={b:.4f}" if isinstance(b, float) else f"{a}={b}" for a, b in v.items()))
print("== rerank ==")
for f in sorted(glob.glob(str(CACHE / "rerank_*.json"))):
    r = json.load(open(f))
    print(f"  {r['dataset']:8s} {r['model'].split('/')[-1]:28s} zf={r['zf_ndcg']:.4f}")
    for k, v in r["k"].items():
        print(f"     k={k:>2}: pure {v['pure_ndcg']:.4f} interpCV {v['interp_cv_ndcg']:.4f} (beta {v['beta']}) "
              f"lat {v['lat']['mean_ms']:.1f} ms | cascade+interp {v['cascade_interp_ndcg']:.4f} adds {v['cascade_added_ms']:.1f} ms")
