"""Gradio UI cho Agentic RAG pháp luật VN.

Chạy: uv run python ui/app.py   (mở http://localhost:7860)
Tab Query: nhập câu hỏi + chọn chiến lược (Agent tự chọn / dense / bm25 / hybrid / graph)
→ câu trả lời có dẫn nguồn + bảng nguồn.
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import gradio as gr
from dotenv import load_dotenv

load_dotenv()

from src.agent.agent import answer_question, generate_answer
from src.retrieval.bm25 import bm25_search
from src.retrieval.dense import dense_search
from src.retrieval.graph import graph_search
from src.retrieval.hybrid import hybrid_search

_MANUAL = {"dense": dense_search, "bm25": bm25_search, "hybrid": hybrid_search, "graph": graph_search}
STRATEGIES = ["Agent (tự chọn)", "dense", "bm25", "hybrid", "graph"]


def _sources(docs):
    rows = []
    for i, d in enumerate(docs, 1):
        m = d.metadata
        rows.append([f"S{i}", m.get("doc_id", ""), m.get("doc_type", ""),
                     m.get("authority", ""), d.page_content[:160].replace("\n", " ")])
    return rows


def do_query(question, strategy):
    if not question.strip():
        return "Nhập câu hỏi đã nhé.", []
    if strategy.startswith("Agent"):
        res = answer_question(question)
        header = f"**Chiến lược agent chọn:** `{res['strategy']}`\n\n"
        return header + res["answer"], _sources(res["docs"])
    docs = _MANUAL[strategy](question, k=5)
    return generate_answer(question, docs), _sources(docs)


with gr.Blocks(title="Agentic RAG — Pháp luật VN", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# ⚖️ Agentic RAG — Hỏi-đáp pháp luật Việt Nam")
    gr.Markdown("LLM tự chọn chiến lược truy xuất (dense · BM25 · hybrid · graph) rồi trả lời có dẫn nguồn.")
    with gr.Row():
        question = gr.Textbox(label="Câu hỏi", lines=2,
                              placeholder="VD: Sắc lệnh này căn cứ vào những văn bản nào?", scale=4)
        strategy = gr.Dropdown(STRATEGIES, value="Agent (tự chọn)", label="Chiến lược", scale=1)
    ask = gr.Button("Hỏi", variant="primary")
    answer = gr.Markdown(label="Câu trả lời")
    sources = gr.Dataframe(headers=["Nguồn", "doc_id", "Loại VB", "Cơ quan", "Trích đoạn"],
                           label="Nguồn trích dẫn", wrap=True)
    ask.click(do_query, inputs=[question, strategy], outputs=[answer, sources])
    question.submit(do_query, inputs=[question, strategy], outputs=[answer, sources])


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, show_error=True)
