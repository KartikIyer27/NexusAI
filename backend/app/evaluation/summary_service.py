
from backend.app.evaluation.dataset_storage import load_dataset


def get_dataset_summary(dataset_id: str) -> dict:
    """
    Generate summary statistics for an evaluation dataset.
    """

    dataset = load_dataset(dataset_id)

    questions = dataset.questions

    total = len(questions)

    pending = sum(
        q.review_status == "pending"
        for q in questions
    )

    verified = sum(
        q.review_status == "verified"
        for q in questions
    )

    rejected = sum(
        q.review_status == "rejected"
        for q in questions
    )

    by_category = {
        category: sum(
            q.category == category
            for q in questions
        )
        for category in [
            "factual",
            "conceptual",
            "multi_hop",
            "unanswerable",
        ]
    }

    by_source = {
        source: sum(
            q.source == source
            for q in questions
        )
        for source in ["gemini", "manual"]
    }

    reviewed = verified + rejected

    review_percentage = (
        round((reviewed / total) * 100, 2)
        if total > 0
        else 0.0
    )

    return {
        "dataset_id": dataset.dataset_id,
        "document_id": dataset.document_id,
        "document_name": dataset.document_name,
        "version": dataset.version,
        "total_questions": total,
        "pending": pending,
        "verified": verified,
        "rejected": rejected,
        "reviewed": reviewed,
        "review_percentage": review_percentage,
        "by_category": by_category,
        "by_source": by_source,
    }
