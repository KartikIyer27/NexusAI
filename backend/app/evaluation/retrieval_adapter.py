
from backend.app.retrieval.search import retrieve
from backend.app.retrieval.hybrid_search import retrieve_hybrid
from backend.app.retrieval.reranked_search import retrieve_reranked


RETRIEVAL_METHODS = {
    "semantic": retrieve,
    "hybrid": retrieve_hybrid,
    "reranked": retrieve_reranked,
}


def retrieve_for_evaluation(
    query: str,
    document_id: str,
    method: str = "semantic",
    top_k: int = 5,
) -> list[dict]:
    """
    Run document-specific retrieval for evaluation.
    """

    if not query.strip():
        raise ValueError("Query cannot be empty.")

    if not document_id.strip():
        raise ValueError("Document ID cannot be empty.")

    if method not in RETRIEVAL_METHODS:
        raise ValueError(
            f"Unsupported retrieval method: {method}."
        )

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    retrieval_function = RETRIEVAL_METHODS[method]

    return retrieval_function(
        query=query,
        top_k=top_k,
        document_id=document_id,
    )
