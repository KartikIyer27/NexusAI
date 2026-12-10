
from backend.app.retrieval.hybrid_search import retrieve_hybrid
from backend.app.retrieval.reranker import rerank


queries = [
    "What is the 80/20 Rule?",
    "Explain the ABCDE Method",
    "What does eating the frog mean?",
    "How do I use ChatGPT?",
]

for query in queries:

    print("\n" + "=" * 70)
    print(f"QUERY: {query}")
    print("=" * 70)

    # Retrieve a larger candidate set.
    candidates = retrieve_hybrid(
        query=query,
        top_k=20,
        candidate_k=30,
        min_score=0.30,
    )

    # Rerank candidates using the cross-encoder.
    results = rerank(
        query=query,
        candidates=candidates,
        top_k=5,
    )

    if not results:
        print("No candidates found.")
        continue

    for rank, result in enumerate(results, start=1):
        print(f"\nRank: {rank}")
        print(f"Chunk: {result['chunk_index']}")
        print(
            f"Reranker score: "
            f"{result['reranker_score']:.4f}"
        )
        print(f"Text: {result['text'][:300]}...")
