# Train-only analysis (before z-fusion and the cascade were added)

5-fold cross-validation x 3 seeds on the TRAIN splits only; no test file is read.
It compared global vs per-question fusion weights, choosing among lists after
retrieval, and BM25-first cascades. Result: one global weight per corpus plus a
one-threshold cascade was as good as anything fancier, so `src/arr/fusion.py`
implements only that. Run from the project root, in order:

    venv\Scripts\python.exe analysis\build.py
    venv\Scripts\python.exe analysis\feats.py
    venv\Scripts\python.exe analysis\h2_fusion.py
    venv\Scripts\python.exe analysis\h2b_robust.py
    venv\Scripts\python.exe analysis\h1_post.py
    venv\Scripts\python.exe analysis\h3_cascade.py
    venv\Scripts\python.exe analysis\h4_features.py
    venv\Scripts\python.exe analysis\final_recipe.py

Caches go to `data/cache/analysis/` (git-ignored).

## Later studies (exploratory, train only)

* `cpu_study/` - BM25 tuning, fusion variants, query expansion, cascade features (CPU only).
* `gpu_study/` - other embedders, in-process embedding latency, cross-encoder reranking.

Paths in `common.py` are relative to this repository. The GPU study needs
`pip install -e .[fast]`; `nomic_ip.py` also needs `transformers<5`. Their outputs (`*_out.txt`, `*.log`)
are kept next to the scripts. The negative-results table in the report (section 6.5)
comes from these runs; `src/arr/deploy.py` is the tested, final version.
