
from backend.app.evaluation.metrics import (
    recall_at_k,
    precision_at_k,
    reciprocal_rank,
    mean_reciprocal_rank,
    ndcg_at_k,
    calculate_metrics,
)


def run_tests():

    retrieved = [20, 40, 10, 50, 30]
    relevant = [10, 20, 30]

    # Recall@3 = 2 / 3
    recall = recall_at_k(retrieved, relevant, k=3)

    assert abs(recall - (2 / 3)) < 1e-6

    # Precision@3 = 2 / 3
    precision = precision_at_k(retrieved, relevant, k=3)

    assert abs(precision - (2 / 3)) < 1e-6

    # First relevant chunk is at rank 1.
    rr = reciprocal_rank(retrieved, relevant)

    assert rr == 1.0

    # MRR for a single query equals reciprocal rank.
    mrr = mean_reciprocal_rank(retrieved, relevant)

    assert mrr == 1.0

    # nDCG must be between 0 and 1.
    ndcg = ndcg_at_k(retrieved, relevant, k=3)

    assert 0.0 <= ndcg <= 1.0

    # Perfect ranking.
    perfect = ndcg_at_k(
        [10, 20, 30],
        [10, 20, 30],
        k=3,
    )

    assert perfect == 1.0

    # No relevant chunks retrieved.
    zero_recall = recall_at_k(
        [40, 50, 60],
        [10, 20],
        k=3,
    )

    assert zero_recall == 0.0

    # Empty retrieval.
    assert precision_at_k([], [10, 20], k=5) == 0.0

    # No relevant chunks in ground truth.
    assert recall_at_k([10, 20], [], k=5) == 0.0
    assert ndcg_at_k([10, 20], [], k=5) == 0.0

    # Combined metric output.
    metrics = calculate_metrics(
        retrieved,
        relevant,
        k=3,
    )

    assert set(metrics.keys()) == {
        "recall@3",
        "precision@3",
        "mrr",
        "ndcg@3",
    }

    # Invalid K.
    try:
        recall_at_k(retrieved, relevant, k=0)
        raise AssertionError("Invalid K was accepted.")
    except ValueError:
        pass

    print("All evaluation metric tests passed!")

    print("\nExample metrics:")
    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")


if __name__ == "__main__":
    run_tests()
