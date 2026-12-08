
from backend.app.ingestion.models import TextChunk


def chunk_text(
    text: str,
    document_id: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> list[TextChunk]:
    """
    Split text into overlapping chunks.

    Args:
        text: Extracted document text.
        document_id: ID of the source document.
        chunk_size: Maximum target chunk size in characters.
        chunk_overlap: Number of overlapping characters.

    Returns:
        A list of TextChunk objects.
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    if chunk_overlap < 0:
        raise ValueError("chunk_overlap cannot be negative")

    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    if not text.strip():
        return []

    chunks = []
    start = 0
    chunk_index = 0
    text_length = len(text)

    while start < text_length:
        end = min(start + chunk_size, text_length)

        # Prefer a natural boundary when the chunk is not the final one.
        if end < text_length:
            search_start = start + int(chunk_size * 0.75)

            paragraph_boundary = text.rfind(
                "\n\n", search_start, end
            )
            line_boundary = text.rfind(
                "\n", search_start, end
            )
            space_boundary = text.rfind(
                " ", search_start, end
            )

            boundary = max(
                paragraph_boundary,
                line_boundary,
                space_boundary,
            )

            if boundary > start:
                end = boundary

        chunk_content = text[start:end].strip()

        if chunk_content:
            chunks.append(
                TextChunk(
                    document_id=document_id,
                    chunk_index=chunk_index,
                    text=chunk_content,
                    start_char=start,
                    end_char=end,
                )
            )

            chunk_index += 1

        if end >= text_length:
            break

        # Move forward while retaining the overlap.
        next_start = end - chunk_overlap

        # Ensure the loop always makes progress.
        start = max(start + 1, next_start)

    return chunks
