"""Chia chunk theo cấu trúc pháp luật: ưu tiên ngắt tại Điều / Khoản / Điểm."""
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import settings

_SEPARATORS = ["\nĐiều ", "\nKhoản ", "\nĐiểm ", "\n\n", "\n", " ", ""]


def _splitter(chunk_size=None, chunk_overlap=None):
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size or settings.chunk_size,
        chunk_overlap=chunk_overlap or settings.chunk_overlap,
        separators=_SEPARATORS,
        keep_separator=True,
    )


def chunk_documents(docs: list[Document]) -> list[Document]:
    chunks = _splitter().split_documents(docs)
    for i, c in enumerate(chunks):
        c.metadata["chunk_index"] = i
        c.metadata["chunk_id"] = f"{c.metadata.get('doc_id','?')}:{i}"
    return chunks
