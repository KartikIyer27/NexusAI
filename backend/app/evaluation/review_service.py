
from backend.app.evaluation.models import (
    EvaluationDataset,
    EvaluationQuestion,
    QuestionCategory,
)

from backend.app.evaluation.dataset_storage import (
    load_dataset,
    save_dataset,
)

from backend.app.ingestion.postgres_storage import (
    load_postgres_chunks as load_chunks,
)


def get_question(
    dataset: EvaluationDataset,
    question_id: str,
) -> EvaluationQuestion:
    """Find a question inside an evaluation dataset."""

    for question in dataset.questions:
        if question.question_id == question_id:
            return question

    raise ValueError(
        f"Question '{question_id}' not found."
    )


def validate_chunk_ids(
    document_id: str,
    chunk_ids: list[int],
) -> list[int]:
    """
    Validate chunk IDs against the actual document chunks.

    Also removes duplicate chunk IDs.
    """

    if any(chunk_id < 0 for chunk_id in chunk_ids):
        raise ValueError(
            "Chunk IDs cannot be negative."
        )

    unique_chunk_ids = list(dict.fromkeys(chunk_ids))

    chunks = load_chunks(document_id)

    if not chunks:
        raise ValueError(
            "No chunks found for the source document."
        )

    available_chunk_ids = {
        chunk.chunk_index
        for chunk in chunks
    }

    invalid_chunk_ids = [
        chunk_id
        for chunk_id in unique_chunk_ids
        if chunk_id not in available_chunk_ids
    ]

    if invalid_chunk_ids:
        raise ValueError(
            f"Invalid chunk IDs: {invalid_chunk_ids}. "
            "These chunks do not exist in the source document."
        )

    return unique_chunk_ids


def validate_evidence(
    category: QuestionCategory,
    relevant_chunk_ids: list[int],
) -> None:
    """
    Validate evidence requirements based on question category.
    """

    if category == "unanswerable":
        if relevant_chunk_ids:
            raise ValueError(
                "Unanswerable questions cannot have "
                "relevant chunk IDs."
            )
        return

    if category == "multi_hop":
        if len(relevant_chunk_ids) < 2:
            raise ValueError(
                "Multi-hop questions require at least "
                "two distinct relevant chunks."
            )
        return

    if not relevant_chunk_ids:
        raise ValueError(
            "Answerable questions require at least "
            "one relevant chunk."
        )


def update_question(
    dataset_id: str,
    question_id: str,
    query: str | None = None,
    category: QuestionCategory | None = None,
    relevant_chunk_ids: list[int] | None = None,
) -> EvaluationDataset:
    """
    Update question text, category, or relevant chunk IDs.

    Any modification resets the review status to pending.
    """

    dataset = load_dataset(dataset_id)

    question = get_question(dataset, question_id)

    if query is not None:
        if len(query.strip()) < 3:
            raise ValueError(
                "Question must contain at least 3 characters."
            )

        question.query = query.strip()

    if category is not None:
        question.category = category

    if relevant_chunk_ids is not None:
        question.relevant_chunk_ids = validate_chunk_ids(
            dataset.document_id,
            relevant_chunk_ids,
        )

    # Any modification requires a fresh review.
    question.review_status = "pending"
    question.is_verified = False

    dataset.version += 1

    save_dataset(dataset)

    return dataset


def verify_question(
    dataset_id: str,
    question_id: str,
) -> EvaluationDataset:
    """
    Approve a question after validating its evidence labels.
    """

    dataset = load_dataset(dataset_id)

    question = get_question(dataset, question_id)

    # Validate that all evidence chunks actually exist.
    chunk_ids = validate_chunk_ids(
        dataset.document_id,
        question.relevant_chunk_ids,
    )

    # Validate category-specific evidence requirements.
    validate_evidence(
        category=question.category,
        relevant_chunk_ids=chunk_ids,
    )

    question.relevant_chunk_ids = chunk_ids

    question.review_status = "verified"
    question.is_verified = True

    dataset.version += 1

    save_dataset(dataset)

    return dataset


def reject_question(
    dataset_id: str,
    question_id: str,
) -> EvaluationDataset:
    """
    Reject a question that is unsuitable for evaluation.
    """

    dataset = load_dataset(dataset_id)

    question = get_question(dataset, question_id)

    question.review_status = "rejected"
    question.is_verified = False

    dataset.version += 1

    save_dataset(dataset)

    return dataset
