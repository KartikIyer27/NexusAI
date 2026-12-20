
from backend.app.retrieval.hybrid_search import retrieve_hybrid
from backend.app.retrieval.reranker import rerank


def retrieve_reranked(
    query: str,
    top_k: int = 5,
    candidate_k: int = 30,
    min_score: float | None = 0.30,
    document_id: str | None = None,
) -> list[dict]:
    """
    Semantic + BM25 + RRF + cross-encoder reranking.

    Optionally restrict retrieval to one document.
    """

    if not query.strip():
        raise ValueError("Query cannot be empty.")

    if top_k <= 0 or candidate_k <= 0:
        raise ValueError(
            "top_k and candidate_k must be greater than zero."
        )

    candidates = retrieve_hybrid(
        query=query,
        top_k=candidate_k,
        candidate_k=candidate_k,
        min_score=min_score,
        document_id=document_id,
    )

    if not candidates:
        return []

    return rerank(
        query=query,
        candidates=candidates,
        top_k=top_k,
    )
