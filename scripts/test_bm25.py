
from backend.app.retrieval.bm25 import retrieve_bm25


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

    results = retrieve_bm25(query=query, top_k=3)

    if not results:
        print("No results found.")
        continue

    for rank, result in enumerate(results, start=1):
        print(f"\nRank: {rank}")
        print(f"Document: {result['document_id']}")
        print(f"Chunk index: {result['chunk_index']}")
        print(f"BM25 score: {result['bm25_score']:.4f}")
        print(f"Text: {result['text'][:300]}...")
