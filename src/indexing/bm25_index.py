"""Lexical index BM25 với tách từ tiếng Việt (underthesea).

Quan trọng: cùng một tokenizer khi index và khi query, nếu không điểm BM25 sai.
"""
import pickle

from rank_bm25 import BM25Okapi
from underthesea import word_tokenize

from src.config import settings


def tokenize_vi(text: str) -> list[str]:
    return [t.lower() for t in word_tokenize(text or "") if t.strip()]


def build_bm25(chunks) -> int:
    corpus = [tokenize_vi(c.page_content) for c in chunks]
    bm25 = BM25Okapi(corpus)
    payload = {
        "bm25": bm25,
        "records": [{"text": c.page_content, "metadata": c.metadata} for c in chunks],
    }
    settings.bm25_path.parent.mkdir(parents=True, exist_ok=True)
    with open(settings.bm25_path, "wb") as f:
        pickle.dump(payload, f)
    return len(chunks)


def load_bm25():
    with open(settings.bm25_path, "rb") as f:
        return pickle.load(f)
