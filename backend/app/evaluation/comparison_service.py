from backend.app.evaluation.evaluation_result_storage import (
    list_evaluation_results,
)


def compare_evaluation_methods(
    dataset_id: str,
    top_k: int = 5,
) -> dict:
    """
    Compare the latest saved evaluation run for each retrieval
    method, using the same dataset and top_k value.

    No retrieval or LLM calls are performed here.
    """

    if not dataset_id:
        raise ValueError("dataset_id cannot be empty.")

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    saved_results = list_evaluation_results(
        dataset_id=dataset_id
    )

    # Keep only runs that use the requested top_k.
    matching_results = [
        result
        for result in saved_results
        if result.get("top_k") == top_k
    ]

    if not matching_results:
        raise ValueError(
            "No evaluation results found for this dataset "
            f"with top_k={top_k}."
        )

    # Results are already sorted newest-first by storage.
    # Keep only the latest run for each retrieval method.
    latest_by_method = {}

    for result in matching_results:
        method = result["retrieval_method"]

        if method not in latest_by_method:
            latest_by_method[method] = result

    # Prepare comparison data.
    comparison = {}

    for method, result in latest_by_method.items():
        comparison[method] = {
            "evaluation_id": result["evaluation_id"],
            "evaluated_at": result["evaluated_at"],
            "average_metrics": result["average_metrics"],
            "question_results": result["question_results"],
            "answerable_questions_evaluated": (
                result["answerable_questions_evaluated"]
            ),
            "unanswerable_questions_evaluated": (
                result["unanswerable_questions_evaluated"]
            ),
        }

    # Calculate the best method independently for each metric.
    metric_names = set()

    for result in comparison.values():
        metric_names.update(
            result["average_metrics"].keys()
        )

    best_methods = {}

    for metric_name in sorted(metric_names):
        available_scores = {
            method: result["average_metrics"][metric_name]
            for method, result in comparison.items()
            if metric_name in result["average_metrics"]
        }

        if available_scores:
            best_method = max(
                available_scores,
                key=available_scores.get,
            )

            best_methods[metric_name] = {
                "method": best_method,
                "score": available_scores[best_method],
            }

    return {
        "dataset_id": dataset_id,
        "top_k": top_k,
        "methods_compared": list(comparison.keys()),
        "comparison": comparison,
        "best_methods": best_methods,
    }