from collections import defaultdict
from datetime import datetime, timezone
from uuid import uuid4

from backend.app.evaluation.dataset_storage import load_dataset
from backend.app.evaluation.metrics import calculate_metrics
from backend.app.evaluation.retrieval_adapter import (
    retrieve_for_evaluation,
)
from backend.app.evaluation.evaluation_result_storage import (
    save_evaluation_result,
)


def run_evaluation(
    dataset_id: str,
    method: str = "semantic",
    top_k: int = 5,
) -> dict:
    """
    Evaluate a retrieval method using a verified dataset.

    Answerable questions are evaluated using retrieval metrics.
    Unanswerable questions are tracked separately.

    Every evaluation run is saved as a JSON file.
    """

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    dataset = load_dataset(dataset_id)

    verified_questions = [
        question
        for question in dataset.questions
        if question.review_status == "verified"
        and question.is_verified
    ]

    if not verified_questions:
        raise ValueError(
            "No verified questions found in this dataset."
        )

    answerable_questions = [
        question
        for question in verified_questions
        if question.category != "unanswerable"
    ]

    unanswerable_questions = [
        question
        for question in verified_questions
        if question.category == "unanswerable"
    ]

    question_results = []
    metric_values = defaultdict(list)

    # --------------------------------------------------
    # Evaluate answerable questions
    # --------------------------------------------------

    for question in answerable_questions:

        retrieved_results = retrieve_for_evaluation(
            query=question.query,
            document_id=dataset.document_id,
            method=method,
            top_k=top_k,
        )

        retrieved_chunk_ids = [
            result["chunk_index"]
            for result in retrieved_results
        ]

        relevant_chunk_ids = question.relevant_chunk_ids

        metrics = calculate_metrics(
            retrieved_chunk_ids=retrieved_chunk_ids,
            relevant_chunk_ids=relevant_chunk_ids,
            k=top_k,
        )

        for metric_name, value in metrics.items():
            metric_values[metric_name].append(value)

        question_results.append({
            "question_id": question.question_id,
            "query": question.query,
            "category": question.category,
            "retrieved_chunk_ids": retrieved_chunk_ids,
            "relevant_chunk_ids": relevant_chunk_ids,
            "metrics": metrics,
        })

    # --------------------------------------------------
    # Evaluate unanswerable questions separately
    # --------------------------------------------------

    unanswerable_results = []

    for question in unanswerable_questions:

        retrieved_results = retrieve_for_evaluation(
            query=question.query,
            document_id=dataset.document_id,
            method=method,
            top_k=top_k,
        )

        retrieved_chunk_ids = [
            result["chunk_index"]
            for result in retrieved_results
        ]

        unanswerable_results.append({
            "question_id": question.question_id,
            "query": question.query,
            "retrieved_chunk_ids": retrieved_chunk_ids,
            "returned_any_chunks": bool(retrieved_chunk_ids),
        })

    # --------------------------------------------------
    # Aggregate metrics
    # --------------------------------------------------

    average_metrics = {
        metric_name: (
            sum(values) / len(values)
            if values else 0.0
        )
        for metric_name, values in metric_values.items()
    }

    evaluated_at = datetime.now(timezone.utc).isoformat()

    # Include a UUID suffix to avoid filename collisions.
    evaluation_id = (
        f"{dataset_id}_{method}_"
        f"{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}_"
        f"{uuid4().hex[:8]}"
    )

    evaluation_result = {
        "evaluation_id": evaluation_id,
        "dataset_id": dataset.dataset_id,
        "document_id": dataset.document_id,
        "document_name": dataset.document_name,
        "retrieval_method": method,
        "top_k": top_k,
        "evaluated_at": evaluated_at,
        "total_verified_questions": len(verified_questions),
        "answerable_questions_evaluated": len(answerable_questions),
        "unanswerable_questions_evaluated": len(unanswerable_questions),
        "average_metrics": average_metrics,
        "question_results": question_results,
        "unanswerable_results": unanswerable_results,
    }

    # --------------------------------------------------
    # Persist evaluation result
    # --------------------------------------------------

    save_evaluation_result(evaluation_result)

    return evaluation_result