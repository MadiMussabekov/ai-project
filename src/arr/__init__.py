"""Adaptive Retrieval Routing for RAG.

An agent looks at each question and chooses one retrieval action
(BM25, dense or hybrid), trading answer quality against latency.
"""

__version__ = "1.0.0"
