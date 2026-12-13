"""Retrieval backends: BM25, dense, hybrid (RRF) and answer generation.

Owner: Altair Kabdrakhmanov.

All three actions share one interface:  Retriever.search(action, query)
-> SearchResult(doc indices ranked, scores, latency_ms, timing parts).
Latency is wall-clock time measured with time.perf_counter.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import snowballstemmer

from . import llm
from .config import CACHE, EMBED_MODEL, FUSION_DEPTH, TOP_K
from .data import Dataset

# ---------------------------------------------------------------- tokenizer
_STOP = set(
    "a an and are as at be but by for from has have how i if in into is it its of on or "
    "that the their then there these they this to was were what when where which who why "
    "will with do does can you your we our my me should would could not no so than such "
    "any all also been being about after before over under between".split()
)
_stemmer = snowballstemmer.stemmer("english")
_TOKEN = re.compile(r"[a-z0-9]+(?:[._][a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    """Lower-case word tokens with stemming.

    Identifiers such as os.path.join or skip_keys are kept whole (exact match)
    AND split into their parts, so both 'json.dumps' and 'dumps' can match.
    """
    out: list[str] = []
    for tok in _TOKEN.findall(text.lower()):
        if "." in tok or "_" in tok:
            out.append(tok)
            parts = re.split(r"[._]", tok)
        else:
            parts = [tok]
        out.extend(_stemmer.stemWord(p) for p in parts if p and p not in _STOP)
    return out


# --------------------------------------------------------------------- BM25
class BM25Index:
    """Okapi BM25 over a sparse document-term matrix.

    Per-term BM25 weights are precomputed, so a query is a column sum:
    score(d) = sum_{t in q} idf(t) * tf(t,d)*(k1+1) / (tf(t,d) + k1*(1-b+b*|d|/avgdl)).
    """

    def __init__(self, docs: list[str], k1: float = 0.9, b: float = 0.4):
        self.k1, self.b = k1, b
        vocab: dict[str, int] = {}
        rows, cols, vals = [], [], []
        lengths = np.zeros(len(docs), dtype=np.float32)
        for i, doc in enumerate(docs):
            toks = tokenize(doc)
            lengths[i] = len(toks)
            counts: dict[int, int] = {}
            for t in toks:
                j = vocab.setdefault(t, len(vocab))
                counts[j] = counts.get(j, 0) + 1
            rows.extend([i] * len(counts))
            cols.extend(counts.keys())
            vals.extend(counts.values())
        tf = sp.csr_matrix((np.asarray(vals, np.float32), (rows, cols)), shape=(len(docs), len(vocab)))
        n_docs = len(docs)
        df = np.bincount(tf.indices, minlength=len(vocab)).astype(np.float32)
        self.idf = np.log(1 + (n_docs - df + 0.5) / (df + 0.5)).astype(np.float32)
        avgdl = float(lengths.mean()) if n_docs else 1.0
        norm = k1 * (1 - b + b * lengths / avgdl)
        tf = tf.tocoo()
        w = tf.data * (k1 + 1) / (tf.data + norm[tf.row]) * self.idf[tf.col]
        self.weights = sp.csc_matrix((w, (tf.row, tf.col)), shape=tf.shape)
        self.vocab = vocab
        self.n_docs = n_docs

    def term_ids(self, query: str) -> list[int]:
        return [self.vocab[t] for t in tokenize(query) if t in self.vocab]

    def scores(self, query: str) -> np.ndarray:
        ids = self.term_ids(query)
        if not ids:
            return np.zeros(self.n_docs, dtype=np.float32)
        return np.asarray(self.weights[:, ids].sum(axis=1)).ravel()


def top_k(scores: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k largest scores, best first."""
    k = min(k, len(scores))
    idx = np.argpartition(-scores, k - 1)[:k]
    return idx[np.argsort(-scores[idx], kind="stable")]


# -------------------------------------------------------------------- dense
class DenseIndex:
    """Brute-force cosine search over Ollama embeddings (cached on disk)."""

    def __init__(self, ds: Dataset, model: str = EMBED_MODEL, batch: int = 64, max_chars: int = 2000):
        path = CACHE / f"{ds.name}_{model.replace(':', '_')}_docs.npy"
        if path.exists():
            self.vecs = np.load(path)
        else:
            from tqdm import tqdm

            parts = []
            texts = [ds.doc_text(i)[:max_chars] for i in range(len(ds.doc_ids))]
            for s in tqdm(range(0, len(texts), batch), desc=f"embed {ds.name}"):
                parts.append(llm.embed(texts[s:s + batch], model=model, prefix=llm.DOC_PREFIX))
            self.vecs = np.vstack(parts).astype(np.float32)
            np.save(path, self.vecs)
        assert len(self.vecs) == len(ds.doc_ids), "embedding cache does not match corpus"

    def scores(self, qvec: np.ndarray) -> np.ndarray:
        return self.vecs @ qvec


# ------------------------------------------------------------------ fusion
def rrf(rankings: list[np.ndarray], k: int = 60) -> dict[int, float]:
    """Reciprocal rank fusion: score(d) = sum_r 1 / (k + rank_r(d))."""
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, d in enumerate(ranking):
            fused[int(d)] = fused.get(int(d), 0.0) + 1.0 / (k + rank + 1)
    return fused


_QUERY_IDENT = re.compile(r"[a-z_][a-z0-9_]*(?:\.[a-z_][a-z0-9_]*)+|[a-z0-9]+_[a-z0-9_]+")


@dataclass
class SearchResult:
    action: str
    ranking: list[int]                     # document indices, best first
    scores: list[float]
    latency_ms: float
    parts: dict[str, float] = field(default_factory=dict)  # timing breakdown


def zscore(x: np.ndarray) -> np.ndarray:
    return (x - x.mean()) / (x.std() + 1e-12)


class Retriever:
    """Runs any retrieval action on one dataset."""

    def __init__(self, ds: Dataset):
        self.ds = ds
        t0 = time.perf_counter()
        self.bm25 = BM25Index([ds.doc_text(i) for i in range(len(ds.doc_ids))])
        self.dense = DenseIndex(ds)
        self.build_s = time.perf_counter() - t0
        self._titles = [t.lower() for t in ds.titles]

    # Each stage is timed separately so the oracle table can reuse one run.
    def _bm25(self, query: str):
        t0 = time.perf_counter()
        s = self.bm25.scores(query)
        rank = top_k(s, FUSION_DEPTH)
        return rank, s[rank], (time.perf_counter() - t0) * 1000

    def _dense(self, qvec: np.ndarray):
        t0 = time.perf_counter()
        s = self.dense.scores(qvec)
        rank = top_k(s, FUSION_DEPTH)
        return rank, s[rank], (time.perf_counter() - t0) * 1000

    def _fuse(self, query: str, r_bm25: np.ndarray, r_dense: np.ndarray, boost: float = 0.01):
        """RRF plus filename-aware boosting: a candidate whose title contains an
        identifier from the query (e.g. 'json.dumps') gets a small bonus."""
        t0 = time.perf_counter()
        fused = rrf([r_bm25, r_dense])
        idents = _QUERY_IDENT.findall(query.lower())
        if idents:
            for d in fused:
                if any(x in self._titles[d] for x in idents):
                    fused[d] += boost
        order = sorted(fused, key=fused.get, reverse=True)[:FUSION_DEPTH]
        return np.asarray(order), np.asarray([fused[d] for d in order]), (time.perf_counter() - t0) * 1000

    def zfuse(self, s_bm25: np.ndarray, s_dense: np.ndarray, alpha: float):
        """Score fusion (Bruch et al., TOIS 2024): z-normalise both full score vectors
        over the union of their top-100 and mix them, alpha = weight of BM25.

        Unlike RRF it keeps how far apart the scores are, not only the ranks.
        """
        t0 = time.perf_counter()
        cand = np.union1d(top_k(s_bm25, FUSION_DEPTH), top_k(s_dense, FUSION_DEPTH))
        f = alpha * zscore(s_bm25[cand]) + (1 - alpha) * zscore(s_dense[cand])
        o = np.argsort(-f, kind="stable")[:FUSION_DEPTH]
        return cand[o], f[o], (time.perf_counter() - t0) * 1000

    def run_all(self, query: str) -> dict[str, SearchResult]:
        """Run every action once and share the stages (used for the oracle table).

        latency(dense)  = embed + dense search
        latency(hybrid) = bm25 + embed + dense search + fusion  (sequential pipeline)
        """
        rb, sb, tb = self._bm25(query)
        qvec, te = llm.embed_query(query)
        rd, sd, td = self._dense(qvec)
        rh, sh, tf = self._fuse(query, rb, rd)
        parts = {"bm25": tb, "embed": te, "dense": td, "fuse": tf}
        self.last_qvec = qvec
        return {
            "bm25": SearchResult("bm25", rb.tolist(), sb.tolist(), tb, parts),
            "dense": SearchResult("dense", rd.tolist(), sd.tolist(), te + td, parts),
            "hybrid": SearchResult("hybrid", rh.tolist(), sh.tolist(), tb + te + td + tf, parts),
        }

    alpha = 0.35  # BM25 weight for "zfusion"; the experiments set it per dataset from train

    def search(self, action: str, query: str, qvec: np.ndarray | None = None, alpha: float | None = None) -> SearchResult:
        """Run one action. Pass qvec if the query was already embedded (saves a call)."""
        if action == "bm25":
            rb, sb, tb = self._bm25(query)
            return SearchResult(action, rb.tolist(), sb.tolist(), tb, {"bm25": tb})
        te = 0.0
        if qvec is None:
            qvec, te = llm.embed_query(query)
        rd, sd, td = self._dense(qvec)
        if action == "dense":
            return SearchResult(action, rd.tolist(), sd.tolist(), te + td, {"embed": te, "dense": td})
        if action == "hybrid":
            rb, sb, tb = self._bm25(query)
            rh, sh, tf = self._fuse(query, rb, rd)
            return SearchResult(action, rh.tolist(), sh.tolist(), tb + te + td + tf,
                                {"bm25": tb, "embed": te, "dense": td, "fuse": tf})
        if action == "zfusion":
            t0 = time.perf_counter()
            sb = self.bm25.scores(query)
            tb = (time.perf_counter() - t0) * 1000
            t0 = time.perf_counter()
            sdf = self.dense.scores(qvec)
            td = (time.perf_counter() - t0) * 1000
            rz, sz, tf = self.zfuse(sb, sdf, self.alpha if alpha is None else alpha)
            return SearchResult(action, rz.tolist(), sz.tolist(), tb + te + td + tf,
                                {"bm25": tb, "embed": te, "dense": td, "fuse": tf})
        raise ValueError(f"unknown action {action!r}")

    # ----------------------------------------------- query reformulation (MDP)
    def prf_bm25(self, query: str, first: list[int], n_docs: int = 3, n_terms: int = 5) -> SearchResult:
        """Pseudo-relevance feedback: add the top tf-idf terms of the first
        n_docs results to the query and search BM25 again."""
        t0 = time.perf_counter()
        sub = self.bm25.weights[first[:n_docs]]           # BM25 weights of top docs
        term_w = np.asarray(sub.sum(axis=0)).ravel()
        q_ids = set(self.bm25.term_ids(query))
        extra = [j for j in top_k(term_w, n_terms + len(q_ids)) if j not in q_ids][:n_terms]
        s = self.bm25.scores(query) + 0.5 * self._score_ids(extra)
        rank = top_k(s, FUSION_DEPTH)
        return SearchResult("bm25_prf", rank.tolist(), s[rank].tolist(), (time.perf_counter() - t0) * 1000)

    def _score_ids(self, ids: list[int]) -> np.ndarray:
        if not ids:
            return np.zeros(self.bm25.n_docs, dtype=np.float32)
        return np.asarray(self.bm25.weights[:, ids].sum(axis=1)).ravel()

    def prf_dense(self, qvec: np.ndarray, first: list[int], n_docs: int = 3, beta: float = 0.5) -> SearchResult:
        """Rocchio feedback in embedding space: move the query vector towards
        the mean of the first n_docs results, then search again."""
        t0 = time.perf_counter()
        v = qvec + beta * self.dense.vecs[first[:n_docs]].mean(axis=0)
        v /= np.linalg.norm(v) + 1e-12
        rd, sd, _ = self._dense(v)
        return SearchResult("dense_prf", rd.tolist(), sd.tolist(), (time.perf_counter() - t0) * 1000)


# ----------------------------------------------------------- answer step
ANSWER_SYSTEM = (
    "You answer questions using ONLY the numbered sources. Cite sources like [1]. "
    "If the sources do not contain the answer, say you do not know."
)


def generate_answer(question: str, passages: list[str], max_chars: int = 1200) -> str:
    """End-to-end RAG answer from the top passages with the local LLM."""
    ctx = "\n\n".join(f"[{i + 1}] {p[:max_chars]}" for i, p in enumerate(passages))
    prompt = f"Sources:\n{ctx}\n\nQuestion: {question}\nAnswer in at most 4 sentences."
    return llm.chat(prompt, system=ANSWER_SYSTEM, max_tokens=300)


def passages(ds: Dataset, ranking: list[int], k: int = TOP_K) -> list[str]:
    return [ds.doc_text(i) for i in ranking[:k]]
