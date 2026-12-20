from backend.app.evaluation.comparison_service import (
    compare_evaluation_methods,
)


def main():
    dataset_id = input("Enter evaluation dataset ID: ").strip()

    result = compare_evaluation_methods(
        dataset_id=dataset_id,
        top_k=5,
    )

    print("\n========== EVALUATION COMPARISON ==========")

    print(f"Dataset ID: {result['dataset_id']}")
    print(f"Top K: {result['top_k']}")

    print("\nMethods compared:")

    for method in result["methods_compared"]:
        print(f"- {method}")

    print("\nMetric comparison:")

    for method, details in result["comparison"].items():
        print(f"\nMethod: {method}")

        for metric, score in details["average_metrics"].items():
            print(f"{metric}: {score:.4f}")

    print("\nBest method for each metric:")

    for metric, details in result["best_methods"].items():
        print(
            f"{metric}: {details['method']} "
            f"({details['score']:.4f})"
        )

    print("\nComparison completed successfully!")


if __name__ == "__main__":
    main()