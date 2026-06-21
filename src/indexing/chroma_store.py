"""Vector index trên ChromaDB (dense retrieval)."""
from functools import lru_cache

from langchain_chroma import Chroma

from src.config import settings
from src.indexing.embeddings import get_embeddings


@lru_cache(maxsize=1)
def get_store() -> Chroma:
    return Chroma(
        collection_name=settings.collection,
        embedding_function=get_embeddings(),
        persist_directory=str(settings.chroma_dir),
    )


def build_chroma(chunks, reset: bool = True) -> int:
    if reset:
        store = get_store()
        try:
            store.delete_collection()
        except Exception:
            pass
        get_store.cache_clear()
    store = get_store()
    store.add_documents(chunks)
    return len(chunks)
