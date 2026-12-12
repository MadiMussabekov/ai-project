"""State features x(q) of a question: the context of the contextual bandit.

Owner: Madi Mussabekov.

Four groups (used in the feature ablation):
  surface  - length, identifiers, numbers, quotes, question mark
  qtype    - question word one-hot (what / how / why / wh-other / yes-no / statement)
  idf      - pre-retrieval statistics from the BM25 index (mean/max IDF, OOV share)
  embed    - first PCA components of the query embedding
"""
from __future__ import annotations

import re

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from .retrieval import BM25Index, tokenize

_IDENT = re.compile(
    r"[A-Za-z_][A-Za-z0-9_]*\.[A-Za-z_][A-Za-z0-9_.]*"   # dotted: os.path.join
    r"|\b[a-z0-9]+_[a-z0-9_]+\b"                         # snake_case
    r"|\b[a-z]+[A-Z][A-Za-z]+\b|\b[A-Z][a-z]+[A-Z][A-Za-z]+\b"  # camelCase / PascalCase
    r"|\b[A-Z]{2,}[_0-9][A-Z0-9_]*\b"                    # ERR_4012, SIGINT_2
    r"|\w+\(\)"                                          # call()
    r"|\b\w+\.(?:py|txt|json|csv|cfg|toml|ini|log)\b"     # file names
)
_NUM = re.compile(r"\b\d+(?:[.,]\d+)?%?")
_YESNO = ("is", "are", "does", "do", "can", "should", "will", "was", "were", "has", "have", "could", "would")

GROUPS = {
    "surface": ["log_words", "chars_per_word", "has_ident", "n_ident", "has_number", "digit_ratio",
                "has_quote", "is_question"],
    "qtype": ["q_what", "q_how", "q_why", "q_wh_other", "q_yesno", "q_statement"],
    "idf": ["mean_idf", "max_idf", "min_idf", "oov_share", "log_terms"],
}
N_EMBED = 8


def question_type(text: str) -> str:
    first = text.strip().lower().split(" ", 1)[0] if text.strip() else ""
    if first in ("what", "what's"):
        return "what"
    if first == "how":
        return "how"
    if first == "why":
        return "why"
    if first in ("which", "who", "where", "when", "whom", "whose"):
        return "wh_other"
    if first in _YESNO:
        return "yesno"
    return "statement"


def surface_features(text: str) -> dict[str, float]:
    """Cheap features from the raw question string."""
    words = text.split()
    idents = _IDENT.findall(text)
    digits = sum(c.isdigit() for c in text)
    qt = question_type(text)
    f = {
        "log_words": np.log1p(len(words)),
        "chars_per_word": len(text) / max(1, len(words)),
        "has_ident": float(bool(idents)),
        "n_ident": float(len(idents)),
        "has_number": float(bool(_NUM.search(text))),
        "digit_ratio": digits / max(1, len(text)),
        "has_quote": float(any(c in text for c in "\"'`")),
        "is_question": float(text.strip().endswith("?")),
    }
    for t in ("what", "how", "why", "wh_other", "yesno", "statement"):
        f[f"q_{t}"] = float(qt == t)
    return f


def idf_features(text: str, bm25: BM25Index) -> dict[str, float]:
    """Pre-retrieval predictors: rare query terms favour exact keyword match."""
    toks = tokenize(text)
    ids = [bm25.vocab[t] for t in toks if t in bm25.vocab]
    max_possible = np.log(1 + bm25.n_docs)
    idf = bm25.idf[ids] / max_possible if ids else np.zeros(1)
    return {
        "mean_idf": float(idf.mean()),
        "max_idf": float(idf.max()),
        "min_idf": float(idf.min()),
        "oov_share": 1 - len(ids) / max(1, len(toks)),
        "log_terms": np.log1p(len(toks)),
    }


class FeatureExtractor:
    """Builds the standardised feature vector x(q).

    fit() learns the PCA of query embeddings and the scaler on TRAIN queries only.
    `groups` selects feature groups (for ablations); a constant bias is appended.
    """

    def __init__(self, bm25: BM25Index, groups=("surface", "qtype", "idf", "embed")):
        self.bm25 = bm25
        self.groups = tuple(groups)
        self.pca: PCA | None = None
        self.scaler = StandardScaler()

    @property
    def uses_embedding(self) -> bool:
        return "embed" in self.groups

    @property
    def names(self) -> list[str]:
        n = [c for g in ("surface", "qtype", "idf") if g in self.groups for c in GROUPS[g]]
        if self.uses_embedding:
            n += [f"emb_pc{i}" for i in range(N_EMBED)]
        return n + ["bias"]

    def raw(self, text: str, qvec: np.ndarray | None) -> np.ndarray:
        f = {**surface_features(text), **idf_features(text, self.bm25)}
        vals = [f[c] for g in ("surface", "qtype", "idf") if g in self.groups for c in GROUPS[g]]
        if self.uses_embedding:
            vals += list(self.pca.transform(qvec[None, :])[0])
        return np.asarray(vals, dtype=np.float64)

    def fit(self, texts: list[str], qvecs: np.ndarray) -> "FeatureExtractor":
        if self.uses_embedding:
            self.pca = PCA(n_components=N_EMBED, random_state=0).fit(qvecs)
        self.scaler.fit(np.vstack([self.raw(t, v) for t, v in zip(texts, qvecs)]))
        return self

    def transform(self, texts: list[str], qvecs: np.ndarray) -> np.ndarray:
        X = self.scaler.transform(np.vstack([self.raw(t, v) for t, v in zip(texts, qvecs)]))
        X = np.nan_to_num(X)
        return np.hstack([X, np.ones((len(X), 1))])

    def one(self, text: str, qvec: np.ndarray | None) -> np.ndarray:
        return self.transform([text], qvec[None, :] if qvec is not None else np.zeros((1, 1)))[0]
