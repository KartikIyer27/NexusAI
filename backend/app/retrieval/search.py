
from pathlib import Path

from backend.app.core.storage import PROJECT_ROOT
from backend.app.ingestion.chunk_storage import load_chunks
from backend.app.ingestion.embedding_storage import load_embeddings
from backend.app.ingestion.embeddings import embed_query
from backend.app.retrieval.similarity import cosine_similarity


EMBEDDING_DIR = PROJECT_ROOT / "data" / "embeddings"


def retrieve(
    query: str,
    top_k: int = 5,
    min_score: float | None = None,
) -> list[dict]:
    """
    Retrieve the most relevant document chunks for a query.

    Args:
        query: User's question or search text.
        top_k: Maximum number of chunks to return.
        min_score: Optional minimum cosine similarity.

    Returns:
        Ranked chunks with similarity scores and source metadata.
    """

    if not query.strip():
        raise ValueError("Query cannot be empty.")

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    # Convert the user's query into an embedding.
    query_embedding = embed_query(query)

    results = []

    # Each document has its own embedding JSON file.
    for embedding_path in EMBEDDING_DIR.glob("*.json"):
        document_id = embedding_path.stem

        embeddings = load_embeddings(document_id)
        chunks = load_chunks(document_id)

        # Embeddings and chunks must correspond one-to-one.
        if len(embeddings) != len(chunks):
            raise ValueError(
                f"Embedding/chunk count mismatch for "
                f"document {document_id}: "
                f"{len(embeddings)} embeddings, "
                f"{len(chunks)} chunks."
            )

        for chunk, embedding in zip(chunks, embeddings):
            score = cosine_similarity(
                query_embedding,
                embedding,
            )

            if min_score is not None and score < min_score:
                continue

            results.append(
                {
                    "document_id": chunk.document_id,
                    "chunk_index": chunk.chunk_index,
                    "text": chunk.text,
                    "start_char": chunk.start_char,
                    "end_char": chunk.end_char,
                    "similarity_score": score,
                }
            )

    # Highest similarity first.
    results.sort(
        key=lambda item: item["similarity_score"],
        reverse=True,
    )

    return results[:top_k]
