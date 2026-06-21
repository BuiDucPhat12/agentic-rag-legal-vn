# Plan — Project 2: Agentic RAG (hỏi-đáp pháp luật VN)

Build-from-scratch bám đề AIVN. **MVP đợt này = Retrieval layer (Phase 0–4).**
Deep Agents 2 tầng + FastAPI/Gradio = roadmap phase sau.

**Quyết định** (memory `aivn-rag-projects-decisions`):
- LLM agent: **Gemini** (free, đổi từ OpenAI — agent gọi nhiều vòng tốn phí). Lớp LLM đổi provider bằng `.env`.
- Embedding: **BGE-M3 local** (sentence-transformers).
- Vector: **ChromaDB** · Lexical: **BM25** · Graph: **NetworkX** (từ bảng relationships).
- Runtime: `uv` + Python 3.12. Repo mới: **agentic-rag-legal-vn**.

**Dataset** `th1nhng0/vietnamese-legal-documents` (đã recon, 3 config):
- `content`: `id, content_html` · `metadata`: `id, title, loai_van_ban, co_quan_ban_hanh, ngay_ban_hanh, ngay_co_hieu_luc, tinh_trang_hieu_luc, …` · `relationships`: `doc_id, other_doc_id, relationship`.

---

## Phase 0 — Scaffold & runtime ✅ gate: import + BGE-M3 ra vector
- `uv` venv Python 3.12; deps pinned: `langchain>=0.3,<0.4`, **`langchain-core>=0.3,<0.4`** [fix M2], `langchain-community`, `langchain-google-genai>=2.0`, `langchain-chroma>=0.1`, `chromadb`, `rank-bm25`, **`underthesea`** (tách từ tiếng Việt cho BM25) [fix C2], `networkx`, `sentence-transformers`, `datasets`, `beautifulsoup4`, `lxml`, **`markdownify`** (bảng HTML→markdown) [fix M3], `pydantic-settings`, `typer`, `python-dotenv`. Commit `uv.lock` sau khi resolve.
- README ghi yêu cầu máy: **RAM ≥ 4GB, disk ≥ 6GB** (BGE-M3 ~2.2GB) [fix M1].
- Cấu trúc: `configs/`, `src/config.py`, `src/ingestion/{loader,cleaner,chunker}.py`, `src/indexing/{embeddings,chroma_store,bm25_index,graph_index}.py`, `src/retrieval/{dense,bm25,hybrid,reranker,graph}.py`, `src/evaluation/{metrics,gold_set,run_benchmark}.py`. `.env.example`, `.gitignore`, `README.md`.
- **Verify:** import OK + `BAAI/bge-m3` `embed_query("luật")` ra vector (dim 1024).

## Phase 1 — Ingestion ✅ gate: load sample → clean → chunk > 0, graph liên thông
- `loader.py`: tải 3 config từ HF. **[fix C3] Sampling theo quan hệ:** chọn seed doc CÓ trong relationships rồi kéo theo `other_doc_id` (1 hop) để graph liên thông; lọc relationships chỉ giữ cặp mà CẢ HAI id đều trong sample. (default ~500 doc). Join content+metadata → Document; ánh xạ VN→Anh (`loai_van_ban→doc_type`, `co_quan_ban_hanh→authority`, `tinh_trang_hieu_luc→status`…).
- `cleaner.py`: **[fix M3]** `<table>` → markdown (markdownify) trước; `.get_text(separator="\n")` **[fix N3]**; NFC + gộp nhiều newline bằng regex (để separator `\nĐiều ` bắt được).
- `chunker.py`: RecursiveCharacterTextSplitter separators `["\nĐiều ","\nKhoản ","\nĐiểm ","\n\n","\n"," ",""]`.
- **Verify + test:** metadata mapping đúng (status không bị null-drop); clean bỏ HTML, giữ nội dung bảng; chunks > 0; **graph sau sampling có ≥ 40% node degree ≥ 1** (nếu không → tăng sample / ghi rõ graph degenerate).

## Phase 2 — Indexing (3 chỉ mục) ✅ gate: 3 index có dữ liệu
- `embeddings.py`: BGE-M3 (HuggingFaceEmbeddings, normalize).
- `chroma_store.py`: Chroma persistent (dense).
- `bm25_index.py`: **[fix C2]** tách từ tiếng Việt bằng `underthesea.word_tokenize` TRƯỚC khi đưa vào rank-bm25 (cùng tokenizer khi index + khi query); lưu pickle.
- `graph_index.py`: NetworkX DiGraph từ relationships (`doc_id→other_doc_id`, `rel_type`).
- **Verify:** chroma count>0; bm25 built; graph nodes/edges>0.

## Phase 3 — 5 chiến lược retrieval ✅ gate: mỗi chiến lược trả docs
- `dense.py` (Chroma + filter metadata) · `bm25.py` (lexical, cùng tokenizer underthesea) · `hybrid.py` (RRF fuse) · `graph.py` (seed dense → traverse out/in edges, max_hops=2 → mở rộng) · `reranker.py` (**bge-reranker-v2-m3 — OPTIONAL/stretch**; **[fix N2]** skip + warning nếu query đầu > 5s).
- **[fix M4] `scripts/smoke_test.py`:** chạy end-to-end trên 5 doc (load→clean→chunk→index→retrieve), assert doc_id truy xuất nằm trong index — gate trước Phase 4.
- **Verify + test:** RRF hợp nhất đúng; graph multi-hop tìm thêm văn bản liên quan (test trên cặp doc có quan hệ thật trong sample).

## Phase 4 — Đánh giá ✅ gate: bảng benchmark
- `metrics.py`: `recall_at_k`, `ndcg_at_k` (unit test trên list giả).
- **[fix C1] gold set từ ground truth KHÁCH QUAN (relationships):** sinh câu hỏi kiểu "Văn bản nào mà {title} căn cứ/sửa đổi/thay thế?" → `expected_doc_ids` = chính các `other_doc_id` trong bảng relationships (không tự gắn tay). Thêm vài câu ngữ nghĩa để cân bằng. Ground truth có thật → benchmark đáng tin hơn, đặc biệt cho graph.
- `run_benchmark.py`: chạy từng chiến lược → bảng Recall@5 / NDCG@10 (+latency).
- **Verify:** bảng so sánh ≥3 chiến lược; **ghi rõ N câu hỏi + cảnh báo standard error nếu N nhỏ** (kết quả exploratory, không phải eval chuẩn).

## Phase 5 — Polish & ship
- README (kiến trúc + cách chạy + bảng benchmark) + sơ đồ SVG; push repo `agentic-rag-legal-vn` (author Bui Duc Phat, không Claude coauthor; dataset cache + chroma gitignore).
- **[fix N1] README phải có mục "Scope" tường minh:** "Phase hiện tại = retrieval layer + benchmark. Agent (Deep Agents) + FastAPI/Gradio = roadmap" — để người đọc không tưởng đây đã là Agentic RAG hoàn chỉnh.

---

## Roadmap (phase sau, không trong MVP này)
- Deep Agents 2 tầng (orchestrator + Legal RAG agent tự chọn tool) — LLM Gemini.
- FastAPI + Gradio UI.

## Rủi ro
- **BGE-M3 ~2.2GB** tải lần đầu chậm trên Mac; sau cache. Cân nhắc sample nhỏ khi dev.
- **Sampling làm graph thưa:** nếu chỉ sample 300 doc, edge trong relationships có thể trỏ tới doc ngoài sample → graph rời rạc. Giảm thiểu: sample doc + kéo theo doc liên quan 1 hop, hoặc chấp nhận graph thưa cho MVP (ghi rõ).
- **Gold set** tự gắn expected_doc_ids khó chuẩn; MVP hand-craft nhỏ, mang tính tham khảo.
- `langchain-chroma` / `chromadb` đổi API theo version → pin.
- Reranker nặng → optional, không block.
