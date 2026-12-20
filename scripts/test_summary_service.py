
from uuid import uuid4

from backend.app.evaluation.models import (
    EvaluationDataset,
    EvaluationQuestion,
)

from backend.app.evaluation.dataset_storage import (
    save_dataset,
    delete_dataset,
)

from backend.app.evaluation.summary_service import (
    get_dataset_summary,
)


dataset_id = str(uuid4())

dataset = EvaluationDataset(
    dataset_id=dataset_id,
    document_id="test-document",
    document_name="Test Document",
    questions=[
        EvaluationQuestion(
            question_id="Q1",
            query="What is the 80/20 Rule?",
            category="factual",
            relevant_chunk_ids=[45],
            source="gemini",
            review_status="verified",
            is_verified=True,
        ),
        EvaluationQuestion(
            question_id="Q2",
            query="What is the ABCDE Method?",
            category="conceptual",
            relevant_chunk_ids=[71],
            source="manual",
            review_status="pending",
        ),
        EvaluationQuestion(
            question_id="Q3",
            query="How do I use ChatGPT?",
            category="unanswerable",
            source="gemini",
            review_status="rejected",
        ),
        EvaluationQuestion(
            question_id="Q4",
            query="Explain the salami slice method.",
            category="multi_hop",
            relevant_chunk_ids=[151, 154],
            source="gemini",
            review_status="verified",
            is_verified=True,
        ),
    ],
)

save_dataset(dataset)

try:
    summary = get_dataset_summary(dataset_id)

    print("\nDataset Summary")
    print("=" * 50)

    for key, value in summary.items():
        print(f"{key}: {value}")

    assert summary["total_questions"] == 4
    assert summary["pending"] == 1
    assert summary["verified"] == 2
    assert summary["rejected"] == 1
    assert summary["reviewed"] == 3
    assert summary["review_percentage"] == 75.0

    assert summary["by_category"]["factual"] == 1
    assert summary["by_category"]["conceptual"] == 1
    assert summary["by_category"]["multi_hop"] == 1
    assert summary["by_category"]["unanswerable"] == 1

    assert summary["by_source"]["gemini"] == 3
    assert summary["by_source"]["manual"] == 1

    print("\nAll summary service tests passed!")

finally:
    delete_dataset(dataset_id)
    print("Temporary dataset deleted.")
