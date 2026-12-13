"""Datasets: two public BEIR sets and our Python-docs domain corpus.

Owner: Azat Amen (datasets, domain corpus, question labelling).

Every dataset is stored in the BEIR layout so one loader serves all:
    corpus.jsonl   {"_id", "title", "text"}
    queries.jsonl  {"_id", "text", "metadata"}
    qrels/<split>.tsv   query-id  corpus-id  score
"""
from __future__ import annotations

import csv
import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path

from .config import PROCESSED, RAW, SEED

# Max train queries kept per dataset (FiQA has 5,500; 1,000 is enough
# for the routers and keeps the oracle table cheap to build).
MAX_TRAIN = 1000


@dataclass
class Dataset:
    name: str
    doc_ids: list[str]
    titles: list[str]
    texts: list[str]
    queries: dict[str, str]
    qrels: dict[str, dict[str, dict[str, int]]] = field(default_factory=dict)  # split -> qid -> did -> rel
    meta: dict[str, dict] = field(default_factory=dict)  # qid -> query metadata

    def split_queries(self, split: str) -> list[tuple[str, str]]:
        """(qid, text) for every query that has labels in this split."""
        return [(q, self.queries[q]) for q in self.qrels[split] if q in self.queries]

    def doc_text(self, i: int) -> str:
        """Title + text of document i, as fed to the retrievers."""
        return f"{self.titles[i]}\n{self.texts[i]}".strip()


def _dataset_dir(name: str) -> Path:
    return RAW / name if name in ("scifact", "fiqa") else PROCESSED / name


def load_dataset(name: str) -> Dataset:
    """Load a dataset in BEIR layout. Train split is capped at MAX_TRAIN queries."""
    d = _dataset_dir(name)
    if not (d / "corpus.jsonl").exists():
        raise FileNotFoundError(f"{d} missing; run `arr prepare` first")
    doc_ids, titles, texts = [], [], []
    with open(d / "corpus.jsonl", encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            doc_ids.append(str(o["_id"]))
            titles.append(o.get("title", "") or "")
            texts.append(o.get("text", "") or "")
    queries, meta = {}, {}
    with open(d / "queries.jsonl", encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            queries[str(o["_id"])] = o["text"]
            meta[str(o["_id"])] = o.get("metadata", {}) or {}
    qrels: dict[str, dict[str, dict[str, int]]] = {}
    for split_file in sorted((d / "qrels").glob("*.tsv")):
        split = split_file.stem
        rows: dict[str, dict[str, int]] = {}
        with open(split_file, encoding="utf-8") as f:
            reader = csv.reader(f, delimiter="\t")
            next(reader)  # header
            for qid, did, score in reader:
                if int(score) > 0:
                    rows.setdefault(qid, {})[did] = int(score)
        if split == "train" and len(rows) > MAX_TRAIN:
            keep = sorted(rows)
            random.Random(SEED).shuffle(keep)
            rows = {q: rows[q] for q in sorted(keep[:MAX_TRAIN])}
        qrels[split] = rows
    return Dataset(name, doc_ids, titles, texts, queries, qrels, meta)


# ---------------------------------------------------------------------------
# Domain corpus: Python standard-library documentation (plain-text build).
# Rich in exact identifiers (json.dumps, FileNotFoundError, os.path.join),
# which is the case where keyword search should beat embeddings.
# ---------------------------------------------------------------------------

DOMAIN_MODULES = [
    "os", "os.path", "pathlib", "shutil", "glob", "tempfile", "io", "json", "csv",
    "pickle", "sqlite3", "zipfile", "tarfile", "gzip", "re", "string", "textwrap",
    "datetime", "time", "calendar", "collections", "itertools", "functools",
    "heapq", "bisect", "copy", "enum", "dataclasses", "typing", "abc", "contextlib",
    "argparse", "logging", "configparser", "subprocess", "threading",
    "multiprocessing", "concurrent.futures", "asyncio-task", "queue", "socket",
    "ssl", "select", "signal", "urllib.request", "urllib.parse", "http.client",
    "hashlib", "hmac", "secrets", "base64", "uuid", "random", "statistics", "math",
    "decimal", "fractions", "struct", "unittest", "unittest.mock", "doctest",
    "traceback", "warnings", "inspect", "exceptions", "functions", "stdtypes",
    "venv", "sys", "importlib", "timeit",
]

_UNDERLINE = re.compile(r"^([*=\-~^\"])\1{3,}\s*$")
_WORD = re.compile(r"\S+")


def _chunk_doc(module: str, text: str, target_words: int = 180) -> list[tuple[str, str]]:
    """Split one docs page into (title, passage) chunks of about target_words.

    A chunk never crosses a section heading; the heading becomes part of the title.
    """
    lines = text.splitlines()
    sections: list[tuple[str, list[str]]] = [(module, [])]
    i = 0
    while i < len(lines):
        line = lines[i]
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        if line.strip() and _UNDERLINE.match(nxt) and not _UNDERLINE.match(line):
            sections.append((line.strip().strip('"'), []))
            i += 2
            continue
        if not _UNDERLINE.match(line):
            sections[-1][1].append(line)
        i += 1

    chunks = []
    for heading, body in sections:
        paras = [p.strip("\n") for p in "\n".join(body).split("\n\n") if p.strip()]
        buf: list[str] = []
        words = 0
        for p in paras:
            n = len(_WORD.findall(p))
            if buf and words + n > target_words:
                chunks.append((heading, "\n\n".join(buf)))
                buf, words = [], 0
            buf.append(p)
            words += n
        if buf and words >= 15:
            chunks.append((heading, "\n\n".join(buf)))
    title_prefix = module.replace("-", " ")
    return [(f"{title_prefix} | {h}" if h != module else title_prefix, b) for h, b in chunks]


def build_domain_corpus() -> Path:
    """Chunk the selected library pages into data/processed/pydocs/corpus.jsonl."""
    root = next((RAW / "pydocs").glob("python-*-docs-text"))
    out = PROCESSED / "pydocs"
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(out / "corpus.jsonl", "w", encoding="utf-8") as f:
        for mod in DOMAIN_MODULES:
            # Newer docs builds moved built-in pages from library/ to builtins/.
            page = next((p for p in (root / "library" / f"{mod}.txt", root / "builtins" / f"{mod}.txt")
                         if p.exists()), root / "library" / f"{mod}.txt")
            if not page.exists():
                print(f"  skip {mod}: not in this docs build")
                continue
            for j, (title, body) in enumerate(_chunk_doc(mod, page.read_text(encoding="utf-8"))):
                f.write(json.dumps({"_id": f"{mod}#{j}", "title": title, "text": body}) + "\n")
                n += 1
    print(f"domain corpus: {n} passages from {len(DOMAIN_MODULES)} pages")
    return out


# ---------------------------------------------------------------------------
# Question generation for the domain corpus.
# The local LLM writes one question per sampled passage; that passage is
# the gold label. Half the questions name an exact identifier, half are
# paraphrased without names, so both retrieval regimes are represented.
# ---------------------------------------------------------------------------

_IDENT = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+\b|\b[a-z]+_[a-z0-9_]+\b|\b[A-Z][a-z]+(?:[A-Z][a-z]+)+\b")

_PROMPTS = {
    "identifier": (
        "You write search questions for Python documentation.\n"
        "Read the passage and write ONE question a developer might type into search, "
        "answered by this passage. The question MUST contain an exact identifier from "
        "the passage (a function, class, method, exception or parameter name, written exactly).\n"
        'Return JSON: {{"question": "..."}}\n\nPassage title: {title}\nPassage:\n{text}'
    ),
    "conceptual": (
        "You write search questions for Python documentation.\n"
        "Read the passage and write ONE natural question a developer might ask, answered "
        "by this passage. Do NOT use any function, class, module or parameter names: "
        "describe the need in plain words, as a beginner would.\n"
        'Return JSON: {{"question": "..."}}\n\nPassage title: {title}\nPassage:\n{text}'
    ),
}


def generate_domain_questions(n_total: int = 300, seed: int = SEED) -> None:
    """Write queries.jsonl, qrels/train.tsv, qrels/test.tsv and a spot-check CSV."""
    from .llm import chat_json

    d = PROCESSED / "pydocs"
    ds_docs = [json.loads(l) for l in open(d / "corpus.jsonl", encoding="utf-8")]
    rng = random.Random(seed)
    # Prefer passages with some substance and at least one identifier.
    pool = [o for o in ds_docs if len(o["text"].split()) >= 50 and _IDENT.search(o["text"])]
    rng.shuffle(pool)

    rows = []
    for o in pool:
        if len(rows) >= n_total:
            break
        qtype = "identifier" if len(rows) % 2 == 0 else "conceptual"
        ans = chat_json(_PROMPTS[qtype].format(title=o["title"], text=o["text"][:2500]),
                        temperature=0.3, max_tokens=120)
        q = str(ans.get("question", "")).strip()
        if not (12 <= len(q) <= 300):
            continue
        has_id = bool(_IDENT.search(q)) or "(" in q
        if (qtype == "identifier") != has_id:  # keep only questions that obey their type
            continue
        rows.append({"qid": f"pd{len(rows):03d}", "question": q, "qtype": qtype, "gold": o["_id"],
                     "gold_title": o["title"]})
        if len(rows) % 25 == 0:
            print(f"  {len(rows)}/{n_total} questions")

    rng.shuffle(rows)
    half = len(rows) // 2
    (d / "qrels").mkdir(exist_ok=True)
    with open(d / "queries.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({"_id": r["qid"], "text": r["question"], "metadata": {"qtype": r["qtype"]}}) + "\n")
    for split, part in (("train", rows[:half]), ("test", rows[half:])):
        with open(d / "qrels" / f"{split}.tsv", "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, delimiter="\t")
            w.writerow(["query-id", "corpus-id", "score"])
            for r in part:
                w.writerow([r["qid"], r["gold"], 1])
    # Spot-check sheet for the team: mark ok=0 to drop a bad question.
    with open(d / "spot_check.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["qid", "qtype", "question", "gold", "gold_title", "ok"])
        w.writeheader()
        for r in rows:
            w.writerow({**r, "ok": 1})
    print(f"domain questions: {len(rows)} ({half} train / {len(rows) - half} test)")


def apply_spot_check() -> None:
    """Drop questions the team marked ok=0 in spot_check.csv from the qrels files."""
    d = PROCESSED / "pydocs"
    bad = {r["qid"] for r in csv.DictReader(open(d / "spot_check.csv", encoding="utf-8")) if r["ok"].strip() == "0"}
    for split in ("train", "test"):
        p = d / "qrels" / f"{split}.tsv"
        lines = p.read_text(encoding="utf-8").splitlines()
        kept = [lines[0]] + [l for l in lines[1:] if l.split("\t")[0] not in bad]
        p.write_text("\n".join(kept) + "\n", encoding="utf-8")
    print(f"removed {len(bad)} questions marked bad")


# ---------------------------------------------------------------------------
# Automatic review of the generated domain questions (before the human check).
# ---------------------------------------------------------------------------

_VERIFY = (
    "You check a search benchmark. Is the QUESTION a clear, self-contained question that "
    "the PASSAGE answers (fully or mostly)? Say no if the question is vague, refers to "
    '"this passage" or "the text", is not about Python, or the passage does not contain the answer.\n'
    'Return JSON: {{"answerable": true|false, "reason": "<max 12 words>"}}\n\n'
    "QUESTION: {q}\n\nPASSAGE ({title}):\n{text}"
)
_SELF_REF = re.compile(r"\b(this|the|above|given|following) (passage|text|section|document|snippet|example|module|function|library)\b", re.I)


def verify_domain_questions() -> None:
    """LLM check that each gold passage answers its question; flags go to spot_check.csv.

    Adds columns llm_ok, llm_reason, overlap (share of question words found in the
    gold passage: a high share favours BM25). A question is set to ok=0 when the
    LLM says it is not answerable or it refers to "this passage". The team then
    reviews the sheet (flip ok back to 1 if the LLM was wrong) and runs
    apply_spot_check().
    """
    from .llm import chat_json

    d = PROCESSED / "pydocs"
    docs = {o["_id"]: o for o in (json.loads(l) for l in open(d / "corpus.jsonl", encoding="utf-8"))}
    rows = list(csv.DictReader(open(d / "spot_check.csv", encoding="utf-8")))
    for r in rows:
        g = docs[r["gold"]]
        ans = chat_json(_VERIFY.format(q=r["question"], title=g["title"], text=g["text"][:2500]), max_tokens=60)
        words = set(re.findall(r"[a-z_][a-z0-9_.]+", r["question"].lower()))
        body = (g["title"] + " " + g["text"]).lower()
        r["overlap"] = round(sum(w in body for w in words) / max(1, len(words)), 2)
        r["llm_ok"] = int(bool(ans.get("answerable", True)))
        r["llm_reason"] = str(ans.get("reason", ""))[:100]
        r.setdefault("review", "")
        if not r["llm_ok"] or _SELF_REF.search(r["question"]):
            r["ok"] = 0
    with open(d / "spot_check.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["qid", "qtype", "question", "gold", "gold_title", "llm_ok", "llm_reason", "overlap", "review", "ok"])
        w.writeheader()
        w.writerows(rows)
    bad = sum(str(r["ok"]) == "0" for r in rows)
    print(f"flagged {bad} of {len(rows)} questions; review spot_check.csv, then apply_spot_check()")
