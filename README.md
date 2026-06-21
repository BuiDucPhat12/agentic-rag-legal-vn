# ⚖️ Agentic RAG — Hỏi-đáp văn bản pháp luật Việt Nam

Hệ thống truy xuất văn bản pháp luật tiếng Việt với **nhiều chiến lược retrieval** (dense, BM25,
hybrid, **graph traversal** theo quan hệ văn bản) — nền tảng cho một Agentic RAG mà LLM tự chọn
chiến lược phù hợp từng câu hỏi.

Xây **from scratch** để hiểu sâu retrieval đa chiến lược + graph retrieval trên dữ liệu pháp luật thật.

> Bài tập lớn AI VIET NAM (AIO2025) — tự cài đặt lại theo kiến trúc đề.

## 🖼️ Demo

LLM (Gemini) **tự chọn chiến lược** truy xuất rồi trả lời có dẫn nguồn — ở đây câu hỏi về quan hệ
văn bản, agent tự chọn **graph**:

![Agentic RAG UI](docs/ui_answer.png)

## 🎯 Scope

| | Thành phần | Trạng thái |
|---|---|---|
| ✅ | Ingestion: tải dataset HF → làm sạch HTML → chunk theo Điều/Khoản/Điểm | **Phase này** |
| ✅ | 3 chỉ mục: **ChromaDB** (vector) · **BM25** (lexical, tách từ tiếng Việt) · **Graph** (NetworkX) | **Phase này** |
| ✅ | 5 chiến lược retrieval: dense · BM25 · hybrid+RRF · graph · reranker | **Phase này** |
| ✅ | Benchmark Recall@5 / NDCG@10 (ground truth khách quan từ quan hệ văn bản) | **Phase này** |
| ✅ | **Agent**: LLM (Gemini) tool-calling tự chọn chiến lược retrieval rồi trả lời có dẫn nguồn | **Phase này** |
| ✅ | **Gradio UI**: hỏi-đáp + chọn chiến lược (Agent/dense/bm25/hybrid/graph) | **Phase này** |
| 🔜 | Deep Agents 2 tầng (orchestrator + ingestion agent), FastAPI, đánh giá LLM-as-judge | Roadmap |

## 🏗️ Kiến trúc

![Kiến trúc](docs/architecture.svg)

## 🧰 Tech stack

| Thành phần | Lựa chọn |
|---|---|
| Môi trường | Python 3.12 · [`uv`](https://docs.astral.sh/uv/) |
| Vector store | ChromaDB |
| Lexical | BM25 (`rank-bm25`) + tách từ `underthesea` |
| Graph | NetworkX (quan hệ sửa đổi / dẫn chiếu / căn cứ) |
| Embedding | `BAAI/bge-m3` (đa ngôn ngữ, 1024-dim) |
| Fusion | Reciprocal Rank Fusion (RRF) |
| Reranker | `BAAI/bge-reranker-v2-m3` (optional) |
| LLM (phase agent) | Google Gemini (`gemini-2.5-flash`) |
| Dataset | [`th1nhng0/vietnamese-legal-documents`](https://huggingface.co/datasets/th1nhng0/vietnamese-legal-documents) |

## 📊 Kết quả benchmark

Trên gold set sinh từ **ground truth khách quan** (bảng quan hệ văn bản) — câu hỏi dạng
"Văn bản X căn cứ/dẫn chiếu văn bản nào?":

| Chiến lược | Recall@5 | NDCG@10 | Latency |
|---|---|---|---|
| Dense | 0.417 | 0.356 | ~660ms |
| BM25 | 0.133 | 0.111 | ~20ms |
| Hybrid + RRF | 0.261 | 0.282 | ~97ms |
| **Graph** | **0.433** | **0.433** | ~172ms |

**Nhận xét:** câu hỏi mang tính quan hệ → **Graph traversal thắng** cả Recall lẫn NDCG nhờ đi theo
cạnh quan hệ giữa văn bản. BM25 thuần yếu vì đây là truy vấn ngữ nghĩa-quan hệ, không phải khớp từ khóa.
*(Gold set ~15 câu — kết quả exploratory, không phải evaluation chuẩn.)*

## 🚀 Chạy thử

```bash
uv sync                                       # cài deps (uv tự lo Python 3.12)
cp .env.example .env                          # LLM key chỉ cần ở phase agent
uv run python -m scripts.ingest --sample 300  # ingest + build 3 chỉ mục
uv run python -m scripts.smoke_test           # kiểm tra 4 chiến lược
uv run python -m src.evaluation.run_benchmark # bảng so sánh
uv run python ui/app.py                       # Gradio UI tại http://localhost:7860 (cần GOOGLE_API_KEY)
```
Yêu cầu máy: RAM ≥ 4GB, disk ≥ 6GB (BGE-M3 ~2.2GB). LLM dùng Gemini (free) — điền `GOOGLE_API_KEY` vào `.env` cho phần agent/UI.

## 📂 Cấu trúc

```
src/
├── config.py · llm.py (Gemini)
├── ingestion/   loader.py (sample theo quan hệ) · cleaner.py (table→md) · chunker.py (Điều/Khoản/Điểm)
├── indexing/    embeddings.py · chroma_store.py · bm25_index.py · graph_index.py
├── retrieval/   dense · bm25 · hybrid (RRF) · graph · reranker
├── agent/       tools.py (retrieval→LangChain tools) · agent.py (tool-calling Reason–Act–Observe)
└── evaluation/  metrics.py · gold_set.py (từ relationships) · run_benchmark.py
scripts/         ingest.py · smoke_test.py        ui/  app.py (Gradio)
```

## 🗺️ Roadmap
- [x] Retrieval layer (5 chiến lược) + benchmark
- [x] Agent tool-calling (Gemini tự chọn chiến lược) + Gradio UI
- [ ] Deep Agents 2 tầng: orchestrator + ingestion agent
- [ ] FastAPI serving, mở rộng gold set, đánh giá LLM-as-judge

---
*Author: Bùi Đức Phát — Data Analyst, học AI engineering theo hướng build-from-scratch.*
