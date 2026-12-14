from backend.app.evaluation.evaluation_result_storage import (
    list_evaluation_results,
    load_evaluation_result,
)


def main():
    # Load all saved evaluation results
    results = list_evaluation_results()

    if not results:
        print("No evaluation results found.")
        return

    print(f"\nTotal saved evaluation runs: {len(results)}")

    print("\nAvailable evaluation runs:")

    for result in results:
        print(
            f"\nEvaluation ID: {result['evaluation_id']}"
            f"\nMethod: {result['retrieval_method']}"
            f"\nDataset: {result['dataset_id']}"
            f"\nMetrics: {result['average_metrics']}"
        )

    # Load the most recent evaluation
    latest_result = results[0]

    loaded_result = load_evaluation_result(
        latest_result["evaluation_id"]
    )

    assert (
        loaded_result["evaluation_id"]
        == latest_result["evaluation_id"]
    )

    print("\nSuccessfully loaded the latest evaluation result!")


if __name__ == "__main__":
    main()