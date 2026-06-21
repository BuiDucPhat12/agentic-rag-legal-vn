"""Hybrid retrieval = hợp nhất dense + BM25 bằng Reciprocal Rank Fusion (RRF)."""
from src.config import settings
from src.retrieval.bm25 import bm25_search
from src.retrieval.dense import dense_search


def _rrf(rankings: list[list], k_const: int) -> dict:
    scores = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking):
            cid = doc.metadata.get("chunk_id")
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k_const + rank)
    return scores


def hybrid_search(query: str, k: int | None = None):
    k = k or settings.top_k
    dense = dense_search(query, k=k * 4)
    lex = bm25_search(query, k=k * 4)
    docmap = {}
    for doc in dense + lex:
        docmap.setdefault(doc.metadata.get("chunk_id"), doc)
    scores = _rrf([dense, lex], settings.rrf_k)
    top = sorted(scores, key=scores.get, reverse=True)[:k]
    return [docmap[c] for c in top]
