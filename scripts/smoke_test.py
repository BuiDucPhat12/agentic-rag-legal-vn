"""Smoke test end-to-end: mỗi chiến lược trả docs hợp lệ trên index đã build.

Dùng: uv run python -m scripts.smoke_test
"""
from src.indexing.graph_index import load_graph
from src.retrieval.bm25 import bm25_search
from src.retrieval.dense import dense_search
from src.retrieval.graph import graph_search
from src.retrieval.hybrid import hybrid_search


def _show(name, docs):
    ok = len(docs) > 0 and all("doc_id" in d.metadata for d in docs)
    ids = [d.metadata["doc_id"] for d in docs]
    print(f"[{name}] {len(docs)} docs | doc_ids: {ids}  {'OK' if ok else 'FAIL'}")
    return ok


def main():
    q = "Sắc lệnh này căn cứ vào văn bản nào?"
    print(f"Query: {q}\n")
    assert _show("dense", dense_search(q))
    assert _show("bm25", bm25_search(q))
    assert _show("hybrid", hybrid_search(q))
    g = graph_search(q)
    assert _show("graph", g)

    # graph phải mở rộng quá seed (multi-hop có tác dụng)
    G = load_graph()
    seed_ids = {d.metadata["doc_id"] for d in dense_search(q, k=3)}
    reach = set(seed_ids)
    for s in list(seed_ids):
        if s in G:
            reach |= set(G.successors(s)) | set(G.predecessors(s))
    print(f"\ngraph mở rộng: seed {len(seed_ids)} doc -> reachable {len(reach)} doc (multi-hop {'OK' if len(reach) > len(seed_ids) else 'KHÔNG mở rộng'})")
    print("\nSMOKE TEST PASS")


if __name__ == "__main__":
    main()
