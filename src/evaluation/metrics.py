"""Metric retrieval: Recall@k và NDCG@k (đánh giá ở mức document)."""
import math


def recall_at_k(retrieved_ids: list[str], relevant_ids, k: int) -> float:
    rel = set(relevant_ids)
    if not rel:
        return 0.0
    hits = sum(1 for d in retrieved_ids[:k] if d in rel)
    return hits / len(rel)


def ndcg_at_k(retrieved_ids: list[str], relevant_ids, k: int) -> float:
    rel = set(relevant_ids)
    dcg = sum(1.0 / math.log2(i + 2) for i, d in enumerate(retrieved_ids[:k]) if d in rel)
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(len(rel), k)))
    return dcg / ideal if ideal > 0 else 0.0
