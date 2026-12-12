"""Precompute k nearest neighbours of every document in the cached embedding space (cosine)."""
import numpy as np
from common import *

def knn(name, k=10):
    p = CACHE / f"knn_{name}.npy"
    if p.exists():
        return np.load(p)
    D = np.load(ROOT / f"data/cache/{name}_nomic-embed-text_docs.npy").astype(np.float32)
    out = np.zeros((len(D), k), np.int32)
    for s in range(0, len(D), 2000):
        S = D[s:s + 2000] @ D.T
        S[np.arange(S.shape[0]), np.arange(s, s + S.shape[0])] = -9
        idx = np.argpartition(-S, k, axis=1)[:, :k]
        o = np.argsort(-np.take_along_axis(S, idx, 1), 1)
        out[s:s + 2000] = np.take_along_axis(idx, o, 1)
    np.save(p, out)
    return out

if __name__ == "__main__":
    for n in DS:
        print(n, knn(n).shape)
