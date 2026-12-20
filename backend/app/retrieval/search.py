from backend.app.retrieval.vector_search import retrieve_pgvector


def retrieve(
    query: str,
    top_k: int = 5,
    min_score: float | None = None,
    document_id: str | None = None,
) -> list[dict]:

    return retrieve_pgvector(
        query=query,
        top_k=top_k,
        min_score=min_score,
        document_id=document_id,
    )