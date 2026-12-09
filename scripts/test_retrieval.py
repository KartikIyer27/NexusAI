
from backend.app.retrieval.search import retrieve


query = input("Enter a question about your uploaded documents: ")

results = retrieve(
    query=query,
    top_k=3,
)

if not results:
    print("No matching chunks found.")
else:
    for rank, result in enumerate(results, start=1):
        print(f"\nRank: {rank}")
        print(f"Document ID: {result['document_id']}")
        print(f"Chunk index: {result['chunk_index']}")
        print(
            f"Similarity: "
            f"{result['similarity_score']:.4f}"
        )
        print(f"Text:\n{result['text']}")
