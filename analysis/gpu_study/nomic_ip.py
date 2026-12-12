"""In-process nomic-embed-text-v1.5 query embedding with plain transformers (fp16 CUDA), mean pooling.

Needs transformers<5 (nomic's remote code). usage: python nomic_ip.py DATASET [DATASET...]
"""
import json
import sys
import time

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from common import CACHE, DS

tok = AutoTokenizer.from_pretrained("nomic-ai/nomic-embed-text-v1.5")
model = AutoModel.from_pretrained("nomic-ai/nomic-embed-text-v1.5", trust_remote_code=True,
                                  torch_dtype=torch.float16).cuda().eval()


@torch.inference_mode()
def enc(texts):
    b = tok(texts, padding=True, truncation=True, max_length=512, return_tensors="pt").to("cuda")
    h = model(**b)[0]
    m = b["attention_mask"].unsqueeze(-1).to(h.dtype)
    v = (h * m).sum(1) / m.sum(1)
    v = torch.nn.functional.normalize(v.float(), dim=-1)
    return v.cpu().numpy()


for name in sys.argv[1:]:
    ds = DS(name)
    Q = np.vstack([enc(["search_query: " + q]) for q in ds.queries])
    np.save(CACHE / f"{name}_ip_nomic-embed-text-v1.5_qtrain.npy", Q)
    qs = ds.queries[:210]
    for q in qs[:10]:
        enc(["search_query: " + q])
    ts = []
    for q in qs[10:]:
        t0 = time.perf_counter()
        enc(["search_query: " + q])
        ts.append((time.perf_counter() - t0) * 1000)
    res = {"model": "nomic-ai/nomic-embed-text-v1.5", "device": "cuda", "dataset": name,
           "median_ms": float(np.median(ts)), "mean_ms": float(np.mean(ts)), "p95_ms": float(np.percentile(ts, 95))}
    print(json.dumps(res), flush=True)
    (CACHE / f"lat_ip_nomic-embed-text-v1.5_{name}.json").write_text(json.dumps(res))
