import json
import math

from backend.app.core.database import get_connection
from backend.app.ingestion.registry import load_documents
from backend.app.ingestion.chunk_storage import load_chunks
from backend.app.ingestion.embedding_storage import load_embeddings

from backend.app.ingestion.postgres_storage import (
    initialize_document_schema,
    save_document_bundle,
)


def migrate_documents():

    initialize_document_schema()

    documents = load_documents()

    total_chunks = 0

    print(f"Found {len(documents)} documents.")
    print()

    for document in documents:

        document_id = document.document_id

        chunks = load_chunks(document_id)
        embeddings = load_embeddings(document_id)

        print(f"Migrating: {document.filename}")

        save_document_bundle(
            metadata=document,
            chunks=chunks,
            embeddings=embeddings,
        )

        # Verify migrated chunk data and embeddings.

        with get_connection() as connection:

            rows = connection.execute(
                """
                SELECT
                    chunk_index,
                    text,
                    start_char,
                    end_char,
                    vector_dims(embedding) AS dimension,
                    embedding::text AS embedding_text
                FROM document_chunks
                WHERE document_id = %s
                ORDER BY chunk_index
                """,
                (document_id,),
            ).fetchall()

        expected = {
            chunk.chunk_index: (chunk, embedding)
            for chunk, embedding in zip(chunks, embeddings)
        }

        if len(rows) != len(expected):
            raise RuntimeError("Migrated chunk count mismatch.")

        for row in rows:

            chunk, embedding = expected[row["chunk_index"]]

            assert row["dimension"] == 384
            assert row["text"] == chunk.text
            assert row["start_char"] == chunk.start_char
            assert row["end_char"] == chunk.end_char

            stored_embedding = json.loads(
                row["embedding_text"]
            )

            assert len(stored_embedding) == len(embedding)

            assert all(
                math.isclose(
                    actual,
                    original,
                    rel_tol=1e-6,
                    abs_tol=1e-7,
                )
                for actual, original in zip(
                    stored_embedding,
                    embedding,
                )
            )

        total_chunks += len(rows)

        print(
            f"PASS: {len(rows)} chunks and embeddings migrated."
        )

        print()

    print("Migration completed successfully.")
    print(f"Documents migrated: {len(documents)}")
    print(f"Chunks migrated: {total_chunks}")


if __name__ == "__main__":
    migrate_documents()