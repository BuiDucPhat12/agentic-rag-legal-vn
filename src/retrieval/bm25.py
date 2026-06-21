"""BM25 lexical retrieval (cùng tokenizer tiếng Việt với lúc index)."""
from functools import lru_cache

from langchain_core.documents import Document

from src.config import settings
from src.indexing.bm25_index import load_bm25, tokenize_vi


@lru_cache(maxsize=1)
def _data():
    return load_bm25()


def bm25_search(query: str, k: int | None = None):
    d = _data()
    bm25, records = d["bm25"], d["records"]
    scores = bm25.get_scores(tokenize_vi(query))
    k = k or settings.top_k
    idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
    return [Document(page_content=records[i]["text"], metadata=records[i]["metadata"]) for i in idx]
