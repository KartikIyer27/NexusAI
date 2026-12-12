
from uuid import uuid4

from backend.app.evaluation.models import (
    EvaluationDataset,
    EvaluationQuestion,
)

from backend.app.evaluation.dataset_storage import (
    save_dataset,
    load_dataset,
)

from backend.app.evaluation.question_generator import (
    generate_evaluation_questions,
)


def create_evaluation_dataset(
    document_id: str,
    document_name: str,
) -> EvaluationDataset:
    """
    Create an empty evaluation dataset for a document.
    """

    if not document_id.strip():
        raise ValueError("document_id cannot be empty.")

    if not document_name.strip():
        raise ValueError("document_name cannot be empty.")

    dataset = EvaluationDataset(
        dataset_id=str(uuid4()),
        document_id=document_id,
        document_name=document_name,
        questions=[],
        version=1,
    )

    save_dataset(dataset)

    return dataset


def add_generated_questions(
    dataset_id: str,
    questions_per_category: int = 2,
) -> EvaluationDataset:
    """
    Generate questions using Gemini and add them to an existing
    evaluation dataset.
    """

    dataset = load_dataset(dataset_id)

    generated_questions = generate_evaluation_questions(
        document_id=dataset.document_id,
        questions_per_category=questions_per_category,
    )

    existing_queries = {
        question.query.strip().lower()
        for question in dataset.questions
    }

    added_count = 0

    for question in generated_questions:

        normalized_query = question.query.strip().lower()

        if normalized_query in existing_queries:
            continue

        dataset.questions.append(question)
        existing_queries.add(normalized_query)
        added_count += 1

    if added_count > 0:
        dataset.version += 1
        save_dataset(dataset)

    return dataset


def add_manual_question(
    dataset_id: str,
    query: str,
    category: str,
    relevant_chunk_ids: list[int] | None = None,
) -> EvaluationDataset:
    """
    Add a manually created question to an evaluation dataset.

    Manual questions are also unverified initially.
    """

    if not query.strip():
        raise ValueError("Question cannot be empty.")

    dataset = load_dataset(dataset_id)

    normalized_query = query.strip().lower()

    existing_queries = {
        question.query.strip().lower()
        for question in dataset.questions
    }

    if normalized_query in existing_queries:
        raise ValueError(
            "This question already exists in the dataset."
        )

    question = EvaluationQuestion(
        question_id=f"MAN-{uuid4().hex[:8]}",
        query=query.strip(),
        category=category,
        relevant_chunk_ids=relevant_chunk_ids or [],
        is_verified=False,
        source="manual",
    )

    dataset.questions.append(question)
    dataset.version += 1

    save_dataset(dataset)

    return dataset


def get_evaluation_dataset(
    dataset_id: str,
) -> EvaluationDataset:
    """
    Retrieve an evaluation dataset.
    """

    return load_dataset(dataset_id)
