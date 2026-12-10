
import re

from rank_bm25 import BM25Okapi

from backend.app.core.storage import PROJECT_ROOT
from backend.app.ingestion.chunk_storage import load_chunks


CHUNK_DIR = PROJECT_ROOT / "data" / "chunks"


def tokenize(text: str) -> list[str]:
    """
    Convert text into lowercase word tokens.
    """
    return re.findall(r"\b\w+\b", text.lower())


def retrieve_bm25(
    query: str,
    top_k: int = 5,
) -> list[dict]:
    """
    Retrieve relevant chunks using BM25 keyword-based ranking.

    Args:
        query: User's search query.
        top_k: Maximum number of chunks to return.

    Returns:
        Ranked chunks with BM25 scores and source metadata.
    """

    if not query.strip():
        raise ValueError("Query cannot be empty.")

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    query_tokens = tokenize(query)

    if not query_tokens:
        return []

    results = []

    # Each document has its own chunk JSON file.
    for chunk_path in CHUNK_DIR.glob("*.json"):
        document_id = chunk_path.stem
        chunks = load_chunks(document_id)

        if not chunks:
            continue

        # Tokenize every chunk in the document.
        tokenized_chunks = [
            tokenize(chunk.text)
            for chunk in chunks
        ]

        # Exclude chunks that contain no tokens.
        valid_entries = [
            (chunk, tokens)
            for chunk, tokens in zip(chunks, tokenized_chunks)
            if tokens
        ]

        if not valid_entries:
            continue

        valid_chunks = [
            entry[0] for entry in valid_entries
        ]

        corpus = [
            entry[1] for entry in valid_entries
        ]

        # Build BM25 index for this document.
        bm25 = BM25Okapi(corpus)

        # Calculate BM25 scores for the query.
        scores = bm25.get_scores(query_tokens)

        for chunk, score in zip(valid_chunks, scores):
            results.append(
                {
                    "document_id": chunk.document_id,
                    "chunk_index": chunk.chunk_index,
                    "text": chunk.text,
                    "start_char": chunk.start_char,
                    "end_char": chunk.end_char,
                    "bm25_score": float(score),
                }
            )

    # Highest BM25 score first.
    results.sort(
        key=lambda item: item["bm25_score"],
        reverse=True,
    )

    return results[:top_k]
