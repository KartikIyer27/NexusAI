
import math


def validate_inputs(
    retrieved_chunk_ids: list[int],
    relevant_chunk_ids: list[int],
    k: int,
) -> None:
    """Validate evaluation metric inputs."""

    if k <= 0:
        raise ValueError("k must be greater than zero.")

    if any(chunk_id < 0 for chunk_id in retrieved_chunk_ids):
        raise ValueError("Retrieved chunk IDs cannot be negative.")

    if any(chunk_id < 0 for chunk_id in relevant_chunk_ids):
        raise ValueError("Relevant chunk IDs cannot be negative.")


def recall_at_k(
    retrieved_chunk_ids: list[int],
    relevant_chunk_ids: list[int],
    k: int = 5,
) -> float:
    """
    Fraction of relevant chunks retrieved within top K.
    """

    validate_inputs(retrieved_chunk_ids, relevant_chunk_ids, k)

    relevant = set(relevant_chunk_ids)

    if not relevant:
        return 0.0

    retrieved = set(retrieved_chunk_ids[:k])

    return len(retrieved & relevant) / len(relevant)


def precision_at_k(
    retrieved_chunk_ids: list[int],
    relevant_chunk_ids: list[int],
    k: int = 5,
) -> float:
    """
    Fraction of top K retrieved chunks that are relevant.

    The denominator is K, even if fewer than K results
    are returned.
    """

    validate_inputs(retrieved_chunk_ids, relevant_chunk_ids, k)

    if not retrieved_chunk_ids:
        return 0.0

    relevant = set(relevant_chunk_ids)
    retrieved = retrieved_chunk_ids[:k]

    relevant_count = sum(
        chunk_id in relevant
        for chunk_id in retrieved
    )

    return relevant_count / k


def reciprocal_rank(
    retrieved_chunk_ids: list[int],
    relevant_chunk_ids: list[int],
) -> float:
    """
    Reciprocal rank of the first relevant retrieved chunk.
    """

    relevant = set(relevant_chunk_ids)

    if not relevant:
        return 0.0

    for rank, chunk_id in enumerate(retrieved_chunk_ids, start=1):
        if chunk_id in relevant:
            return 1.0 / rank

    return 0.0


def mean_reciprocal_rank(
    retrieved_chunk_ids: list[int],
    relevant_chunk_ids: list[int],
) -> float:
    """
    MRR for a single query.

    Dataset-level MRR will be calculated by averaging
    reciprocal ranks across queries.
    """

    return reciprocal_rank(
        retrieved_chunk_ids,
        relevant_chunk_ids,
    )


def ndcg_at_k(
    retrieved_chunk_ids: list[int],
    relevant_chunk_ids: list[int],
    k: int = 5,
) -> float:
    """
    Normalized Discounted Cumulative Gain at K.

    Uses binary relevance:
    1 = relevant chunk
    0 = irrelevant chunk
    """

    validate_inputs(retrieved_chunk_ids, relevant_chunk_ids, k)

    relevant = set(relevant_chunk_ids)

    if not relevant:
        return 0.0

    retrieved = retrieved_chunk_ids[:k]

    dcg = 0.0

    for rank, chunk_id in enumerate(retrieved, start=1):
        relevance = 1 if chunk_id in relevant else 0

        dcg += relevance / math.log2(rank + 1)

    ideal_relevant_count = min(len(relevant), k)

    idcg = sum(
        1.0 / math.log2(rank + 1)
        for rank in range(1, ideal_relevant_count + 1)
    )

    if idcg == 0:
        return 0.0

    return dcg / idcg


def calculate_metrics(
    retrieved_chunk_ids: list[int],
    relevant_chunk_ids: list[int],
    k: int = 5,
) -> dict:
    """
    Calculate all retrieval metrics for one query.
    """

    return {
        f"recall@{k}": recall_at_k(
            retrieved_chunk_ids,
            relevant_chunk_ids,
            k,
        ),
        f"precision@{k}": precision_at_k(
            retrieved_chunk_ids,
            relevant_chunk_ids,
            k,
        ),
        "mrr": mean_reciprocal_rank(
            retrieved_chunk_ids,
            relevant_chunk_ids,
        ),
        f"ndcg@{k}": ndcg_at_k(
            retrieved_chunk_ids,
            relevant_chunk_ids,
            k,
        ),
    }
