import logging

from time import perf_counter

from pgvector import Vector
from pgvector.psycopg import register_vector

from backend.app.core.database import get_connection
from backend.app.ingestion.embeddings import embed_query


logger = logging.getLogger("uvicorn.error")


def retrieve_pgvector(
    query: str,
    top_k: int = 5,
    min_score: float | None = None,
    document_id: str | None = None,
) -> list[dict]:

    if not query.strip():
        raise ValueError("Query cannot be empty.")

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    embedding_start = perf_counter()

    query_embedding = Vector(
        embed_query(query)
    )

    logger.info(
        "[PGVECTOR] Query embedding: %.3f seconds",
        perf_counter() - embedding_start,
    )

    search_start = perf_counter()

    params = [query_embedding]

    sql = """
        WITH scored_chunks AS (
            SELECT
                document_id,
                chunk_index,
                text,
                start_char,
                end_char,
                1 - (embedding <=> %s) AS similarity_score
            FROM document_chunks
            WHERE TRUE
    """

    if document_id is not None:

        sql += " AND document_id = %s"
        params.append(document_id)

    sql += """
        )
        SELECT *
        FROM scored_chunks
        WHERE similarity_score IS NOT NULL
    """

    if min_score is not None:

        sql += " AND similarity_score >= %s"
        params.append(min_score)

    sql += """
        ORDER BY similarity_score DESC,
                 document_id,
                 chunk_index
        LIMIT %s
    """

    params.append(top_k)

    with get_connection() as connection:

        register_vector(connection)

        results = connection.execute(
            sql,
            params,
        ).fetchall()

    logger.info(
        "[PGVECTOR] Vector search: %.3f seconds | Chunks: %d",
        perf_counter() - search_start,
        len(results),
    )

    return results