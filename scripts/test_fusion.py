
from backend.app.retrieval.fusion import reciprocal_rank_fusion


semantic_results = [
    {"document_id": "doc1", "chunk_index": 10, "similarity_score": 0.90},
    {"document_id": "doc1", "chunk_index": 20, "similarity_score": 0.85},
    {"document_id": "doc1", "chunk_index": 30, "similarity_score": 0.80},
    {"document_id": "doc1", "chunk_index": 40, "similarity_score": 0.75},
]

bm25_results = [
    {"document_id": "doc1", "chunk_index": 20, "bm25_score": 14.5},
    {"document_id": "doc1", "chunk_index": 30, "bm25_score": 12.2},
    {"document_id": "doc1", "chunk_index": 10, "bm25_score": 10.1},
]

results = reciprocal_rank_fusion(
    ranked_lists=[
        semantic_results,
        bm25_results,
    ],
    top_k=5,
)

print("\nRRF RESULTS")
print("=" * 60)

for rank, result in enumerate(results, start=1):
    print(
        f"Rank: {rank} | "
        f"Chunk: {result['chunk_index']} | "
        f"RRF score: {result['rrf_score']:.6f}"
    )
