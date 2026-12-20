
from backend.app.ingestion.chunk_storage import load_chunks

DOCUMENT_ID = "4468c3d8-fe42-4f2c-9047-b7f401dd150f"

chunks = load_chunks(DOCUMENT_ID)

print(f"Total chunks: {len(chunks)}")

for chunk in chunks:
    print("\n" + "=" * 90)
    print(f"Chunk index: {chunk.chunk_index}")
    print(f"Start: {chunk.start_char} | End: {chunk.end_char}")
    print("-" * 90)
    print(chunk.text)
