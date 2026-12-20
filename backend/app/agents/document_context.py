from backend.app.ingestion.postgres_storage import (
    load_postgres_chunks,
)


def build_document_context(
    document_id: str,
    max_chunks: int = 40,
    start_index: int = 1,
) -> dict:

    if max_chunks < 2:
        raise ValueError("max_chunks must be at least 2.")

    chunks = sorted(
        load_postgres_chunks(document_id),
        key=lambda chunk: chunk.chunk_index,
    )

    if not chunks:
        raise ValueError(
            "Document not found or no chunks available."
        )

    total_chunks = len(chunks)

    if total_chunks > max_chunks:

        indices = [
            round(i * (total_chunks - 1) / (max_chunks - 1))
            for i in range(max_chunks)
        ]

        selected_chunks = [
            chunks[index]
            for index in indices
        ]

    else:
        selected_chunks = chunks

    context_parts = []
    sources = []

    for index, chunk in enumerate(
        selected_chunks,
        start=start_index,
    ):

        source_label = f"S{index}"

        context_parts.append(
            f"[{source_label}]\n"
            f"Document ID: {document_id}\n"
            f"Chunk index: {chunk.chunk_index}\n"
            f"Content:\n{chunk.text}"
        )

        sources.append({
            "source": source_label,
            "document_id": document_id,
            "chunk_index": chunk.chunk_index,
            "text": chunk.text,
            "start_char": chunk.start_char,
            "end_char": chunk.end_char,
            "similarity_score": None,
            "bm25_score": None,
            "rrf_score": None,
            "reranker_score": None,
        })

    return {
        "context": "\n\n".join(context_parts),
        "sources": sources,
        "total_chunks": total_chunks,
        "selected_chunks": len(selected_chunks),
        "full_coverage": len(selected_chunks) == total_chunks,
    }