
from backend.app.evaluation.retrieval_adapter import (
    retrieve_for_evaluation,
)

from backend.app.ingestion.registry import load_documents


def run_tests():

    documents = load_documents()

    if not documents:
        raise RuntimeError(
            "No registered documents found. Upload a document first."
        )

    # Use the first registered document.
    document_id = documents[0].document_id

    query = "What is the 80/20 rule?"

    for method in ["semantic", "hybrid", "reranked"]:

        print(f"\nTesting {method} retrieval...")

        results = retrieve_for_evaluation(
            query=query,
            document_id=document_id,
            method=method,
            top_k=5,
        )

        assert all(
            result["document_id"] == document_id
            for result in results
        ), f"{method} returned chunks from another document."

        print(f"Results returned: {len(results)}")

        for result in results:
            print(
                f"Chunk: {result['chunk_index']} | "
                f"Document: {result['document_id']}"
            )

    print("\nAll document-scoped retrieval tests passed!")


if __name__ == "__main__":
    run_tests()
