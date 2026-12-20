
from backend.app.retrieval.hybrid_search import retrieve_hybrid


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

    results = retrieve_hybrid(
        query=query,
        top_k=5,
        candidate_k=20,
        min_score=0.30,
    )

    if not results:
        print("No relevant results found.")
        continue

    for rank, result in enumerate(results, start=1):
        print(f"\nRank: {rank}")
        print(f"Document: {result['document_id']}")
        print(f"Chunk: {result['chunk_index']}")
        print(f"RRF score: {result['rrf_score']:.6f}")

        if "similarity_score" in result:
            print(
                f"Semantic score: "
                f"{result['similarity_score']:.4f}"
            )

        if "bm25_score" in result:
            print(
                f"BM25 score: "
                f"{result['bm25_score']:.4f}"
            )

        print(f"Text: {result['text'][:300]}...")
