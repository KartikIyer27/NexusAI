
from backend.app.retrieval.reranked_search import retrieve_reranked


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

    results = retrieve_reranked(
        query=query,
        top_k=5,
        candidate_k=30,
    )

    if not results:
        print("No results found.")
        continue

    for rank, result in enumerate(results, start=1):
        print(f"\nRank: {rank}")
        print(f"Chunk: {result['chunk_index']}")
        print(
            f"Reranker score: "
            f"{result['reranker_score']:.4f}"
        )
        print(f"Text: {result['text'][:300]}...")
