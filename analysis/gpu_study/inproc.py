"""In-process query embedding with sentence-transformers (work venv), vs Ollama HTTP.

usage: python inproc.py HF_MODEL QPREFIX DOCSRC DATASET [DATASET...] [--cpu]
  DOCSRC = ollama:<ollama model name>  -> reuse Ollama doc vectors (cache/{ds}_{model}_docs.npy)
         = self:<doc prefix>           -> embed the corpus in-process too
Saves cache/{ds}_ip_{tag}_qtrain.npy (+ _docs.npy) and latency json.
"""
import json
import sys
import time

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from common import CACHE, DS


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    hf, qp, docsrc, names = args[0], args[1], args[2], args[3:]
    dev = "cpu" if "--cpu" in sys.argv else "cuda"
    kw = {} if dev == "cpu" else {"model_kwargs": {"torch_dtype": torch.float16}}
    m = SentenceTransformer(hf, device=dev, trust_remote_code=True, **kw)
    m.max_seq_length = 512
    tag = hf.split("/")[-1] + ("_cpu" if dev == "cpu" else "")
    for name in names:
        ds = DS(name)
        enc = lambda xs, bs=64: m.encode(xs, batch_size=bs, normalize_embeddings=True, convert_to_numpy=True,
                                         show_progress_bar=False).astype(np.float32)
        if docsrc.startswith("self:"):
            dpath = CACHE / f"{name}_ip_{hf.split('/')[-1]}_docs.npy"
            if not dpath.exists():
                dp = docsrc[5:]
                t0 = time.time()
                np.save(dpath, enc([dp + ds.doc_text(i)[:2000] for i in range(len(ds.doc_ids))], 32))
                print(f"{tag} {name} docs {time.time() - t0:.0f}s", flush=True)
        Q = np.vstack([enc([qp + q], 1) for q in ds.queries])
        np.save(CACHE / f"{name}_ip_{tag}_qtrain.npy", Q)
        qs = ds.queries[:210]
        for q in qs[:10]:
            enc([qp + q], 1)
        ts = []
        for q in qs[10:210]:
            t0 = time.perf_counter()
            enc([qp + q], 1)
            ts.append((time.perf_counter() - t0) * 1000)
        ts = np.array(ts)
        res = {"model": hf, "device": dev, "dataset": name, "docsrc": docsrc, "median_ms": float(np.median(ts)),
               "mean_ms": float(ts.mean()), "p95_ms": float(np.percentile(ts, 95))}
        print(json.dumps(res), flush=True)
        (CACHE / f"lat_ip_{tag}_{name}.json").write_text(json.dumps(res))


if __name__ == "__main__":
    main()
