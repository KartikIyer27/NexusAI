
from backend.app.retrieval.search import retrieve
from backend.app.retrieval.bm25 import retrieve_bm25
from backend.app.retrieval.fusion import reciprocal_rank_fusion


def retrieve_hybrid(
    query: str,
    top_k: int = 5,
    candidate_k: int = 20,
    min_score: float | None = None,
    document_id: str | None = None,
) -> list[dict]:

    if not query.strip():
        raise ValueError("Query cannot be empty.")

    if top_k <= 0 or candidate_k <= 0:
        raise ValueError(
            "top_k and candidate_k must be greater than zero."
        )

    semantic_results = retrieve(
        query=query,
        top_k=candidate_k,
        min_score=min_score,
        document_id=document_id,
    )

    bm25_results = retrieve_bm25(
        query=query,
        top_k=candidate_k,
        document_id=document_id,
    )

    bm25_results = [
        result
        for result in bm25_results
        if result["bm25_score"] > 0
    ]

    fused_results = reciprocal_rank_fusion(
        ranked_lists=[
            semantic_results,
            bm25_results,
        ],
        top_k=top_k,
    )

    return fused_results
