import logging
from time import perf_counter

from backend.app.core.storage import PROJECT_ROOT
from backend.app.ingestion.chunk_storage import load_chunks
from backend.app.ingestion.embedding_storage import load_embeddings
from backend.app.ingestion.embeddings import embed_query
from backend.app.retrieval.similarity import cosine_similarity


logger = logging.getLogger("uvicorn.error")

EMBEDDING_DIR = PROJECT_ROOT / "data" / "embeddings"


def retrieve(
    query: str,
    top_k: int = 5,
    min_score: float | None = None,
    document_id: str | None = None,
) -> list[dict]:
    """
    Retrieve the most relevant document chunks.

    If document_id is provided, search only that document.
    Otherwise, search across all documents.
    """

    # --------------------------------------------------
    # 1. Validate input
    # --------------------------------------------------

    if not query.strip():
        raise ValueError("Query cannot be empty.")

    if top_k <= 0:
        raise ValueError(
            "top_k must be greater than zero."
        )

    # --------------------------------------------------
    # 2. Generate query embedding
    # --------------------------------------------------

    embedding_start = perf_counter()

    query_embedding = embed_query(query)

    logger.info(
        "[RETRIEVAL] Query embedding: %.3f seconds",
        perf_counter() - embedding_start,
    )

    # --------------------------------------------------
    # 3. Determine documents to search
    # --------------------------------------------------

    search_start = perf_counter()

    results = []

    if document_id is not None:

        document_ids = [document_id]

    else:

        document_ids = [
            path.stem
            for path in EMBEDDING_DIR.glob("*.json")
        ]

    # --------------------------------------------------
    # 4. Load embeddings and calculate similarity
    # --------------------------------------------------

    for current_document_id in document_ids:

        embeddings = load_embeddings(
            current_document_id
        )

        chunks = load_chunks(
            current_document_id
        )

        if len(embeddings) != len(chunks):

            raise ValueError(
                f"Embedding/chunk count mismatch for "
                f"document {current_document_id}: "
                f"{len(embeddings)} embeddings, "
                f"{len(chunks)} chunks."
            )

        for chunk, embedding in zip(
            chunks,
            embeddings,
        ):

            score = cosine_similarity(
                query_embedding,
                embedding,
            )

            if (
                min_score is not None
                and score < min_score
            ):
                continue

            results.append({
                "document_id": chunk.document_id,
                "chunk_index": chunk.chunk_index,
                "text": chunk.text,
                "start_char": chunk.start_char,
                "end_char": chunk.end_char,
                "similarity_score": score,
            })

    # --------------------------------------------------
    # 5. Sort results by similarity score
    # --------------------------------------------------

    results.sort(
        key=lambda item: item["similarity_score"],
        reverse=True,
    )

    # --------------------------------------------------
    # 6. Log retrieval execution time
    # --------------------------------------------------

    logger.info(
        "[RETRIEVAL] Loading, similarity scoring "
        "and sorting: %.3f seconds",
        perf_counter() - search_start,
    )

    # --------------------------------------------------
    # 7. Return top-K results
    # --------------------------------------------------

    return results[:top_k]