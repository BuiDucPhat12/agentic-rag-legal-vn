"""Graph retrieval: seed bằng dense → duyệt quan hệ (cả 2 chiều) → mở rộng ngữ cảnh.

Hợp với câu hỏi multi-hop pháp luật (vd "văn bản nào sửa đổi/dẫn chiếu X").
"""
from src.config import settings
from src.indexing.chroma_store import get_store
from src.indexing.graph_index import load_graph
from src.retrieval.dense import dense_search


def graph_search(query: str, k: int | None = None, initial_k: int = 3, max_hops: int | None = None):
    k = k or settings.top_k
    max_hops = max_hops or settings.graph_max_hops
    G = load_graph()

    seeds = dense_search(query, k=initial_k)
    seed_ids = {d.metadata["doc_id"] for d in seeds}

    reachable, frontier = set(seed_ids), set(seed_ids)
    for _ in range(max_hops):
        nxt = set()
        for node in frontier:
            if node in G:
                nxt |= set(G.successors(node)) | set(G.predecessors(node))
        nxt -= reachable
        reachable |= nxt
        frontier = nxt
        if not frontier:
            break

    ids = list(reachable)
    flt = {"doc_id": {"$in": ids}} if len(ids) > 1 else {"doc_id": ids[0]}
    return get_store().similarity_search(query, k=k, filter=flt)
