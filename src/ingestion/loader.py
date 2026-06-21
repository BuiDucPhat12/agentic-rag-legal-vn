"""Tải dataset pháp luật từ HF, sample để graph LIÊN THÔNG.

Vấn đề: cột content_html là large_string (>2GB) → datasets cast lỗi → phải ép
feature large_string + streaming. Sampling: lấy pool doc đầu (stream), rồi ưu tiên
giữ các doc CÓ quan hệ trong pool (node có degree>=1) để graph không rời rạc.
"""
import itertools

from datasets import Features, Value, load_dataset
from langchain_core.documents import Document

from src.config import settings

_CONTENT_FEATS = Features({"id": Value("string"), "content_html": Value("large_string")})

_META_MAP = {
    "title": "title", "loai_van_ban": "doc_type", "co_quan_ban_hanh": "authority",
    "ngay_ban_hanh": "issue_date", "ngay_co_hieu_luc": "effective_date",
    "tinh_trang_hieu_luc": "status", "so_ky_hieu": "symbol",
}


def _stream_content(pool_size: int) -> dict[str, str]:
    ds = load_dataset(settings.dataset, "content", split="data", streaming=True, features=_CONTENT_FEATS)
    out = {}
    for r in itertools.islice(ds, pool_size):
        out[str(r["id"])] = r["content_html"]
    return out


def load_corpus(sample_size: int | None = None, pool_size: int | None = None):
    """Trả về (documents, relationships) — keep ưu tiên node có quan hệ → graph liên thông."""
    n = sample_size or settings.sample_size
    pool = pool_size or max(n * 8, 4000)

    content = _stream_content(pool)                      # {id: html} cho pool doc đầu
    present = set(content)

    rel = load_dataset(settings.dataset, "relationships", split="data")
    edges = [(str(r["doc_id"]), str(r["other_doc_id"]), str(r["relationship"])) for r in rel]
    edges_in = [(a, b, t) for a, b, t in edges if a in present and b in present]

    # Ưu tiên giữ node có quan hệ (giữ thứ tự xuất hiện), pad thêm doc lẻ nếu thiếu
    edge_nodes, seen = [], set()
    for a, b, _ in edges_in:
        for x in (a, b):
            if x not in seen:
                seen.add(x); edge_nodes.append(x)
    keep = edge_nodes[:n]
    if len(keep) < n:
        for did in present:
            if did not in seen:
                keep.append(did)
                if len(keep) >= n:
                    break
    keep_set = set(keep)
    rel_in = [{"doc_id": a, "other_doc_id": b, "relationship": t}
              for a, b, t in edges_in if a in keep_set and b in keep_set]

    meta_ds = load_dataset(settings.dataset, "metadata", split="data")
    meta = {str(r["id"]): r for r in meta_ds if str(r["id"]) in keep_set}

    docs = []
    for doc_id in keep:
        html = content.get(doc_id)
        if not html:
            continue
        m = meta.get(doc_id, {})
        md = {"doc_id": doc_id}
        for vn, en in _META_MAP.items():
            val = m.get(vn)
            md[en] = "" if val in (None, "None") else str(val)
        docs.append(Document(page_content=html, metadata=md))

    return docs, rel_in
