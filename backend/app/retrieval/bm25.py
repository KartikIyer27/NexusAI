import re

from rank_bm25 import BM25Okapi

from backend.app.ingestion.postgres_storage import (
    load_postgres_documents,
    load_postgres_chunks,
)


def tokenize(text: str) -> list[str]:
    """
    Convert text into lowercase word tokens.
    """

    return re.findall(r"\b\w+\b", text.lower())


def retrieve_bm25(
    query: str,
    top_k: int = 5,
    document_id: str | None = None,
) -> list[dict]:
    """
    Retrieve relevant document chunks using BM25.

    Document chunks are loaded from PostgreSQL.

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
    # 2. Tokenize query
    # --------------------------------------------------

    query_tokens = tokenize(query)

    if not query_tokens:
        return []

    results = []

    # --------------------------------------------------
    # 3. Determine documents to search
    # --------------------------------------------------

    if document_id is not None:

        document_ids = [document_id]

    else:

        document_ids = [
            document.document_id
            for document in load_postgres_documents()
        ]

    # --------------------------------------------------
    # 4. Load document chunks from PostgreSQL
    # --------------------------------------------------

    for current_document_id in document_ids:

        chunks = load_postgres_chunks(
            current_document_id
        )

        if not chunks:
            continue

        # --------------------------------------------------
        # 5. Tokenize document chunks
        # --------------------------------------------------

        tokenized_chunks = [
            tokenize(chunk.text)
            for chunk in chunks
        ]

        valid_entries = [
            (chunk, tokens)
            for chunk, tokens in zip(
                chunks,
                tokenized_chunks,
            )
            if tokens
        ]

        if not valid_entries:
            continue

        valid_chunks = [
            entry[0]
            for entry in valid_entries
        ]

        corpus = [
            entry[1]
            for entry in valid_entries
        ]

        # --------------------------------------------------
        # 6. Calculate BM25 scores
        # --------------------------------------------------

        bm25 = BM25Okapi(corpus)

        scores = bm25.get_scores(
            query_tokens
        )

        # --------------------------------------------------
        # 7. Prepare retrieval results
        # --------------------------------------------------

        for chunk, score in zip(
            valid_chunks,
            scores,
        ):

            results.append({
                "document_id": chunk.document_id,
                "chunk_index": chunk.chunk_index,
                "text": chunk.text,
                "start_char": chunk.start_char,
                "end_char": chunk.end_char,
                "bm25_score": float(score),
            })

    # --------------------------------------------------
    # 8. Sort by BM25 relevance score
    # --------------------------------------------------

    results.sort(
        key=lambda item: item["bm25_score"],
        reverse=True,
    )

    # --------------------------------------------------
    # 9. Return top-K results
    # --------------------------------------------------

    return results[:top_k]