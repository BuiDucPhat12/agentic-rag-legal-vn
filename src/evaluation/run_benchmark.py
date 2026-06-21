"""Benchmark 5 chiến lược retrieval trên gold set (Recall@5, NDCG@10, latency).

Dùng: uv run python -m src.evaluation.run_benchmark   (thêm --reranker để chạy cả reranker)
"""
import time

import typer

from src.evaluation.gold_set import build_gold_set
from src.evaluation.metrics import ndcg_at_k, recall_at_k
from src.retrieval.bm25 import bm25_search
from src.retrieval.dense import dense_search
from src.retrieval.graph import graph_search
from src.retrieval.hybrid import hybrid_search

app = typer.Typer(add_completion=False)
RETRIEVE_K = 10


def _doc_ids(docs):
    seen, out = set(), []
    for d in docs:
        did = d.metadata.get("doc_id")
        if did and did not in seen:
            seen.add(did); out.append(did)
    return out


def _eval(fn, gold):
    rec, ndcg, lat = [], [], []
    for case in gold:
        t0 = time.perf_counter()
        docs = fn(case["question"], k=RETRIEVE_K)
        lat.append((time.perf_counter() - t0) * 1000)
        ids = _doc_ids(docs)
        rec.append(recall_at_k(ids, case["expected_doc_ids"], 5))
        ndcg.append(ndcg_at_k(ids, case["expected_doc_ids"], 10))
    n = len(gold)
    return sum(rec) / n, sum(ndcg) / n, sum(lat) / n


@app.command()
def main(reranker: bool = typer.Option(False, help="Chạy cả reranker (chậm trên CPU)")):
    gold = build_gold_set()
    print(f"Gold set: {len(gold)} câu hỏi (ground truth từ relationships)\n")

    strategies = [
        ("Dense", dense_search),
        ("BM25", bm25_search),
        ("Hybrid+RRF", hybrid_search),
        ("Graph", graph_search),
    ]
    if reranker:
        from src.retrieval.reranker import reranker_search
        strategies.append(("Reranker", reranker_search))

    print(f"{'Chiến lược':<14}{'Recall@5':>10}{'NDCG@10':>10}{'Latency(ms)':>13}")
    print("-" * 47)
    for name, fn in strategies:
        r, n, l = _eval(fn, gold)
        print(f"{name:<14}{r:>10.3f}{n:>10.3f}{l:>13.1f}")
    print(f"\nLƯU Ý: {len(gold)} câu hỏi — kết quả exploratory (standard error lớn), không phải eval chuẩn.")


if __name__ == "__main__":
    app()
