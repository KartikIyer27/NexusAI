
from backend.app.evaluation.dataset_storage import load_dataset
from backend.app.evaluation.evaluation_runner import run_evaluation


def run_tests():

    dataset_id = input("Enter your evaluation dataset ID: ").strip()

    if not dataset_id:
        raise ValueError("Dataset ID cannot be empty.")

    dataset = load_dataset(dataset_id)

    print(f"\nDataset: {dataset.document_name}")
    print(f"Document ID: {dataset.document_id}")

    verified_questions = [
        question
        for question in dataset.questions
        if question.review_status == "verified"
        and question.is_verified
    ]

    print(f"Verified questions: {len(verified_questions)}")

    if not verified_questions:
        raise RuntimeError("No verified questions available.")

    for method in ["semantic", "hybrid", "reranked"]:

        print(f"\n{'=' * 50}")
        print(f"Evaluating: {method}")
        print("=" * 50)

        results = run_evaluation(
            dataset_id=dataset_id,
            method=method,
            top_k=5,
        )

        print("\nAverage metrics:")

        for metric, value in results["average_metrics"].items():
            print(f"{metric}: {value:.4f}")

        print(
            "\nAnswerable questions:",
            results["answerable_questions_evaluated"],
        )

        print(
            "Unanswerable questions:",
            results["unanswerable_questions_evaluated"],
        )

    print("\nAll three evaluation methods executed successfully!")


if __name__ == "__main__":
    run_tests()
