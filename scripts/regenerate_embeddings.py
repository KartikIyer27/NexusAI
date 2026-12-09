from pathlib import Path

from backend.app.ingestion.chunk_storage import load_chunks
from backend.app.ingestion.embeddings import embed_texts
from backend.app.ingestion.embedding_storage import save_embeddings


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHUNK_DIR = PROJECT_ROOT / "data" / "chunks"


def main():
    chunk_files = list(CHUNK_DIR.glob("*.json"))

    if not chunk_files:
        print("No chunk files found.")
        return

    for chunk_file in chunk_files:
        document_id = chunk_file.stem

        chunks = load_chunks(document_id)

        if not chunks:
            print(f"No chunks loaded for {document_id}")
            continue

        texts = [chunk.text for chunk in chunks]

        embeddings = embed_texts(texts)

        save_embeddings(
            document_id=document_id,
            embeddings=embeddings,
        )

        print(
            f"Generated {len(embeddings)} embeddings "
            f"for document {document_id}"
        )


if __name__ == "__main__":
    main()