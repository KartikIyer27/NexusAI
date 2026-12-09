
from backend.app.ingestion.embedding_storage import (
    save_embeddings,
    load_embeddings,
    delete_embeddings,
)


document_id = "test-document-001"

sample_embeddings = [
    [0.1, 0.2, 0.3],
    [0.4, 0.5, 0.6],
]

# Save
save_embeddings(document_id, sample_embeddings)

# Load
loaded_embeddings = load_embeddings(document_id)

assert loaded_embeddings == sample_embeddings

print("Embedding storage test passed!")

# Cleanup
delete_embeddings(document_id)

assert load_embeddings(document_id) == []

print("Embedding deletion test passed!")
