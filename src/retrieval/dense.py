"""Dense retrieval (Chroma + BGE-M3), có thể lọc metadata."""
from src.config import settings
from src.indexing.chroma_store import get_store


def dense_search(query: str, k: int | None = None, filters: dict | None = None):
    return get_store().similarity_search(query, k=k or settings.top_k, filter=filters)
