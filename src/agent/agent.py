"""Legal RAG agent: LLM (Gemini) tự chọn chiến lược retrieval (tool-calling) rồi trả lời có dẫn nguồn.

Vòng lặp Reason–Act–Observe: LLM chọn tool → chạy retrieval → đọc ngữ cảnh → trả lời / gọi tiếp.
"""
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from src.agent.tools import LAST, TOOLS
from src.llm import get_llm

SYSTEM = """Bạn là trợ lý hỏi-đáp pháp luật Việt Nam. Bạn có các công cụ tìm kiếm văn bản.
Chọn công cụ phù hợp với câu hỏi:
- Câu hỏi về QUAN HỆ giữa văn bản (sửa đổi / dẫn chiếu / căn cứ / thay thế) -> graph_retrieval.
- Câu hỏi chứa số hiệu, tên điều luật cụ thể -> bm25_retrieval.
- Câu hỏi ngữ nghĩa khái quát -> dense_retrieval. Không chắc -> hybrid_retrieval.
Sau khi có ngữ cảnh, trả lời NGẮN GỌN bằng tiếng Việt, CHỈ dựa trên ngữ cảnh, chèn trích dẫn [S1][S2].
Nếu ngữ cảnh không đủ, nói rõ là không đủ thông tin."""

_TOOLMAP = {t.name: t for t in TOOLS}


def answer_question(question: str, max_steps: int = 4) -> dict:
    LAST["docs"], LAST["strategy"] = [], None
    llm = get_llm().bind_tools(TOOLS)
    msgs = [SystemMessage(content=SYSTEM), HumanMessage(content=question)]

    ai = AIMessage(content="")
    for _ in range(max_steps):
        ai = llm.invoke(msgs)
        msgs.append(ai)
        if not getattr(ai, "tool_calls", None):
            break
        for tc in ai.tool_calls:
            tool = _TOOLMAP.get(tc["name"])
            result = tool.invoke(tc["args"]) if tool else "Tool không tồn tại."
            msgs.append(ToolMessage(content=result, tool_call_id=tc["id"]))

    return {
        "answer": ai.content or "(không có câu trả lời)",
        "strategy": LAST["strategy"],
        "docs": LAST["docs"],
    }


def generate_answer(question: str, docs) -> str:
    """Sinh câu trả lời có dẫn nguồn từ docs cho sẵn (dùng khi người dùng chọn chiến lược thủ công)."""
    from src.agent.tools import _format

    if not docs:
        return "Tôi không có đủ thông tin trong ngữ cảnh để trả lời."
    prompt = (
        f"{SYSTEM}\n\nNgữ cảnh:\n{_format(docs)}\n\nCâu hỏi: {question}\n\nTrả lời (có [S..]):"
    )
    return get_llm().invoke([HumanMessage(content=prompt)]).content
