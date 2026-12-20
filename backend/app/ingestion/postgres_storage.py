import math

from pgvector import Vector
from pgvector.psycopg import register_vector

from backend.app.core.database import get_connection
from backend.app.ingestion.models import (
    DocumentMetadata,
    TextChunk,
)
from backend.app.ingestion.embeddings import (
    EMBEDDING_DIMENSION,
    MODEL_NAME,
)


def initialize_document_schema():

    with get_connection() as connection:

        connection.execute("""
            CREATE TABLE IF NOT EXISTS documents (
                document_id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                file_type TEXT NOT NULL,
                size_bytes BIGINT NOT NULL,
                storage_path TEXT NOT NULL,
                status TEXT NOT NULL,
                uploaded_at TIMESTAMPTZ NOT NULL,
                embedding_model TEXT NOT NULL
            );
        """)

        connection.execute("""
            CREATE TABLE IF NOT EXISTS document_chunks (
                document_id TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                text TEXT NOT NULL,
                start_char INTEGER NOT NULL,
                end_char INTEGER NOT NULL,
                embedding VECTOR(384) NOT NULL,

                PRIMARY KEY (document_id, chunk_index),

                FOREIGN KEY (document_id)
                    REFERENCES documents(document_id)
                    ON DELETE CASCADE
            );
        """)


def save_document_bundle(
    metadata: DocumentMetadata,
    chunks: list[TextChunk],
    embeddings: list[list[float]],
) -> None:

    if not chunks:
        raise ValueError("Document has no chunks.")

    if len(chunks) != len(embeddings):
        raise ValueError("Chunk and embedding count mismatch.")

    if any(
        chunk.document_id != metadata.document_id
        for chunk in chunks
    ):
        raise ValueError("Chunk document ID mismatch.")

    if len({chunk.chunk_index for chunk in chunks}) != len(chunks):
        raise ValueError("Duplicate chunk indices.")

    for embedding in embeddings:

        if len(embedding) != EMBEDDING_DIMENSION:
            raise ValueError("Invalid embedding dimension.")

        if not all(math.isfinite(value) for value in embedding):
            raise ValueError("Invalid embedding values.")

    with get_connection() as connection:

        register_vector(connection)

        connection.execute(
            """
            INSERT INTO documents (
                document_id,
                filename,
                file_type,
                size_bytes,
                storage_path,
                status,
                uploaded_at,
                embedding_model
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)

            ON CONFLICT (document_id)
            DO UPDATE SET
                filename = EXCLUDED.filename,
                file_type = EXCLUDED.file_type,
                size_bytes = EXCLUDED.size_bytes,
                storage_path = EXCLUDED.storage_path,
                status = EXCLUDED.status,
                uploaded_at = EXCLUDED.uploaded_at,
                embedding_model = EXCLUDED.embedding_model
            """,
            (
                metadata.document_id,
                metadata.filename,
                metadata.file_type,
                metadata.size_bytes,
                metadata.storage_path,
                metadata.status,
                metadata.uploaded_at,
                MODEL_NAME,
            ),
        )

        connection.execute(
            """
            DELETE FROM document_chunks
            WHERE document_id = %s
            """,
            (metadata.document_id,),
        )

        records = [
            (
                metadata.document_id,
                chunk.chunk_index,
                chunk.text,
                chunk.start_char,
                chunk.end_char,
                Vector(embedding),
            )
            for chunk, embedding in zip(
                chunks,
                embeddings,
            )
        ]

        with connection.cursor() as cursor:

            cursor.executemany(
                """
                INSERT INTO document_chunks (
                    document_id,
                    chunk_index,
                    text,
                    start_char,
                    end_char,
                    embedding
                )
                VALUES (%s, %s, %s, %s, %s, %s)
                """,
                records,
            )

def delete_document_bundle(
    document_id: str,
) -> bool:

    with get_connection() as connection:

        connection.execute(
            """
            DELETE FROM conversations
            WHERE document_id = %s
            """,
            (document_id,),
        )

        cursor = connection.execute(
            """
            DELETE FROM documents
            WHERE document_id = %s
            """,
            (document_id,),
        )

        deleted = cursor.rowcount > 0

    return deleted

def load_postgres_documents() -> list[DocumentMetadata]:

    with get_connection() as connection:

        rows = connection.execute("""
            SELECT
                document_id,
                filename,
                file_type,
                size_bytes,
                storage_path,
                status,
                uploaded_at
            FROM documents
            ORDER BY uploaded_at, document_id
        """).fetchall()

    return [
        DocumentMetadata.model_validate(row)
        for row in rows
    ]


def load_postgres_chunks(
    document_id: str,
) -> list[TextChunk]:

    with get_connection() as connection:

        rows = connection.execute(
            """
            SELECT
                document_id,
                chunk_index,
                text,
                start_char,
                end_char
            FROM document_chunks
            WHERE document_id = %s
            ORDER BY chunk_index
            """,
            (document_id,),
        ).fetchall()

    return [
        TextChunk.model_validate(row)
        for row in rows
    ]