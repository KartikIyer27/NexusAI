
from backend.app.ingestion.embeddings import (
    embed_texts,
    embed_query,
    EMBEDDING_DIMENSION,
)


texts = [
    "The transformer architecture uses self-attention.",
    "Self-attention helps models understand relationships between tokens.",
    "The capital of India is New Delhi.",
]

embeddings = embed_texts(texts)

print("Number of embeddings:", len(embeddings))
print("Embedding dimension:", len(embeddings[0]))

assert len(embeddings) == len(texts)
assert len(embeddings[0]) == EMBEDDING_DIMENSION

query_embedding = embed_query(
    "How does self-attention work?"
)

assert len(query_embedding) == EMBEDDING_DIMENSION

print("Embedding test passed!")
