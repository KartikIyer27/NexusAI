
from sentence_transformers import CrossEncoder


MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# Load the model once when this module is imported.
_reranker = None


def get_reranker() -> CrossEncoder:
    """Load and cache the cross-encoder model."""

    global _reranker

    if _reranker is None:
        _reranker = CrossEncoder(
            MODEL_NAME,
            device="cpu",
        )

    return _reranker


def rerank(
    query: str,
    candidates: list[dict],
    top_k: int = 5,
) -> list[dict]:
    """
    Rerank retrieved chunks using cross-encoder relevance scores.
    """

    if not query.strip():
        raise ValueError("Query cannot be empty.")

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    if not candidates:
        return []

    model = get_reranker()

    # Each pair contains the query and one candidate chunk.
    pairs = [
        (query, candidate["text"])
        for candidate in candidates
    ]

    scores = model.predict(pairs)

    reranked_results = []

    for candidate, score in zip(candidates, scores):
        result = candidate.copy()
        result["reranker_score"] = float(score)
        reranked_results.append(result)

    reranked_results.sort(
        key=lambda item: item["reranker_score"],
        reverse=True,
    )

    return reranked_results[:top_k]
