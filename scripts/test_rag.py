
from backend.app.generation.rag import generate_answer


question = input(
    "Ask a question about your uploaded book: "
)

result = generate_answer(
    query=question,
    top_k=3,
)

print("\nAnswer:")
print(result["answer"])

print("\nSources:")

for source in result["sources"]:
    print(
        f"{source['source']} | "
        f"Document: {source['document_id']} | "
        f"Chunk: {source['chunk_index']} | "
        f"Score: {source['similarity_score']:.4f}"
    )
