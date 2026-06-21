from src.evaluation.metrics import ndcg_at_k, recall_at_k


def test_recall_basic():
    assert recall_at_k(["a", "b", "c"], ["b", "x"], 5) == 0.5
    assert recall_at_k(["a", "b"], [], 5) == 0.0
    assert recall_at_k(["a", "b", "c"], ["a"], 2) == 1.0


def test_recall_respects_k():
    assert recall_at_k(["x", "x", "a"], ["a"], 2) == 0.0  # 'a' ngoài top-2


def test_ndcg_perfect_vs_lower():
    top = ndcg_at_k(["a", "b", "c"], ["a", "b"], 10)
    low = ndcg_at_k(["c", "x", "a", "b"], ["a", "b"], 10)
    assert abs(top - 1.0) < 1e-9
    assert low < top
