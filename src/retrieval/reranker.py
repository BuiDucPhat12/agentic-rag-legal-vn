"""Reranker (cross-encoder bge-reranker-v2-m3) — OPTIONAL/stretch.

Trên CPU Mac rất chậm → tự skip + cảnh báo nếu query đầu > 5s.
"""
import time
from functools import lru_cache

from src.config import settings
from src.retrieval.hybrid import hybrid_search

RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"
_SLOW_LIMIT_S = 5.0
_disabled = False


@lru_cache(maxsize=1)
def _model():
    from sentence_transformers import CrossEncoder
    return CrossEncoder(RERANKER_MODEL)


def rerank(query: str, candidates, k: int | None = None):
    global _disabled
    if _disabled or not candidates:
        return candidates[: k or settings.top_k]
    t0 = time.perf_counter()
    scores = _model().predict([[query, d.page_content] for d in candidates])
    if time.perf_counter() - t0 > _SLOW_LIMIT_S:
        print(f"[reranker] WARNING: {time.perf_counter()-t0:.1f}s/query — quá chậm trên CPU.")
    ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
    return [d for d, _ in ranked[: k or settings.top_k]]


def reranker_search(query: str, k: int | None = None):
    k = k or settings.top_k
    cands = hybrid_search(query, k=k * 3)
    return rerank(query, cands, k)
