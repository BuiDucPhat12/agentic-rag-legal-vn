"""Các chiến lược retrieval đóng gói thành LangChain tool để agent (LLM) tự gọi.

Docstring mô tả KHI NÀO dùng tool nào — LLM đọc mô tả này để quyết định.
Mỗi tool lưu lại docs đã truy xuất vào LAST để UI hiển thị nguồn.
"""
from langchain_core.tools import tool

from src.retrieval.bm25 import bm25_search
from src.retrieval.dense import dense_search
from src.retrieval.graph import graph_search
from src.retrieval.hybrid import hybrid_search

# Bộ thu kết quả lượt gần nhất (demo 1 người dùng).
LAST: dict = {"docs": [], "strategy": None}


def _format(docs) -> str:
    if not docs:
        return "Không tìm thấy văn bản liên quan."
    out = []
    for i, d in enumerate(docs, 1):
        m = d.metadata
        head = f"[S{i}] doc_id={m.get('doc_id')} · {m.get('doc_type','')} · {m.get('authority','')}"
        out.append(f"{head}\n{d.page_content[:600]}")
    return "\n\n".join(out)


def _record(docs, strategy):
    LAST["docs"], LAST["strategy"] = docs, strategy
    return _format(docs)


@tool
def dense_retrieval(query: str) -> str:
    """Tìm theo NGỮ NGHĨA (vector). Dùng cho câu hỏi khái quát, diễn đạt tự do, không có số hiệu cụ thể."""
    return _record(dense_search(query, k=5), "dense")


@tool
def bm25_retrieval(query: str) -> str:
    """Tìm theo TỪ KHÓA chính xác. Dùng khi câu hỏi chứa số hiệu văn bản, tên điều luật, thuật ngữ pháp lý đặc thù."""
    return _record(bm25_search(query, k=5), "bm25")


@tool
def hybrid_retrieval(query: str) -> str:
    """Kết hợp từ khóa + ngữ nghĩa (RRF). Lựa chọn an toàn khi không chắc dùng dense hay bm25."""
    return _record(hybrid_search(query, k=5), "hybrid")


@tool
def graph_retrieval(query: str) -> str:
    """Truy xuất theo QUAN HỆ giữa các văn bản (đồ thị). Dùng cho câu hỏi multi-hop: văn bản nào SỬA ĐỔI / DẪN CHIẾU / CĂN CỨ / THAY THẾ văn bản khác."""
    return _record(graph_search(query, k=5), "graph")


TOOLS = [dense_retrieval, bm25_retrieval, hybrid_retrieval, graph_retrieval]
