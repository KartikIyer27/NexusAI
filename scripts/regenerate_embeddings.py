from backend.app.ingestion.embeddings import embed_texts
from backend.app.ingestion.postgres_storage import (
    load_postgres_documents,
    load_postgres_chunks,
    save_document_bundle,
)


def main():
    documents = load_postgres_documents()

    if not documents:
        print("No documents found in PostgreSQL.")
        return

    total_embeddings = 0

    for document in documents:

        document_id = document.document_id
        chunks = load_postgres_chunks(document_id)

        if not chunks:
            print(f"No chunks found for {document.filename}")
            continue

        print(f"Processing: {document.filename}")

        texts = [chunk.text for chunk in chunks]

        embeddings = embed_texts(texts)

        save_document_bundle(
            metadata=document,
            chunks=chunks,
            embeddings=embeddings,
        )

        total_embeddings += len(embeddings)

        print(f"PASS: {len(embeddings)} embeddings regenerated.")

    print("\nEmbedding regeneration completed.")
    print(f"Total embeddings regenerated: {total_embeddings}")


if __name__ == "__main__":
    main()