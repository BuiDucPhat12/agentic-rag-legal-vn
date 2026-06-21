"""Gold set từ ground truth KHÁCH QUAN (bảng relationships) — không tự gắn tay.

Câu hỏi: "Văn bản '{title}' {quan hệ} những văn bản nào?"
expected_doc_ids = chính các văn bản liên quan trong relationships (đã trong sample).
Như vậy benchmark đo thật, đặc biệt làm graph retrieval có ý nghĩa.
"""
from src.indexing.bm25_index import load_bm25
from src.indexing.graph_index import load_graph

_REL_PHRASE = {
    "Văn bản căn cứ": "căn cứ vào",
    "Văn bản dẫn chiếu": "dẫn chiếu đến",
    "Văn bản được hướng dẫn": "được hướng dẫn bởi",
    "Văn bản HD, QĐ chi tiết": "hướng dẫn chi tiết",
    "Văn bản bổ sung": "bổ sung cho",
    "Văn bản được bổ sung": "được bổ sung bởi",
    "Văn bản quy định hết hiệu lực": "làm hết hiệu lực",
}


def build_gold_set(max_questions: int = 15) -> list[dict]:
    G = load_graph()
    titles = {}
    for r in load_bm25()["records"]:
        did = r["metadata"].get("doc_id")
        if did and did not in titles:
            titles[did] = r["metadata"].get("title") or f"văn bản {did}"

    gold = []
    # ưu tiên doc nhiều quan hệ nhất → câu hỏi rõ ground truth
    for src in sorted(G.nodes, key=lambda n: G.out_degree(n), reverse=True):
        outs = list(G.successors(src))
        outs = [o for o in outs if o in titles]
        if not outs or src not in titles:
            continue
        rel_type = G.edges[src, outs[0]].get("rel_type", "")
        phrase = _REL_PHRASE.get(rel_type, "liên quan đến")
        title = titles[src][:80]
        gold.append({
            "question": f"Văn bản \"{title}\" {phrase} (những) văn bản nào?",
            "expected_doc_ids": outs,
            "rel_type": rel_type,
        })
        if len(gold) >= max_questions:
            break
    return gold


if __name__ == "__main__":
    for g in build_gold_set():
        print(f"- {g['question']}  -> expected {g['expected_doc_ids']} ({g['rel_type']})")
