
from backend.app.evaluation.models import (
    EvaluationQuestion,
    EvaluationDataset,
)


# Test 1: New question defaults to pending.

question = EvaluationQuestion(
    question_id="TEST-001",
    query="What is the 80/20 Rule?",
    category="factual",
    relevant_chunk_ids=[45, 46],
)

assert question.review_status == "pending"
assert question.is_verified is False

print("New question defaults passed.")


# Test 2: Existing question data remains compatible.

old_question_data = {
    "question_id": "Q1",
    "query": "What is the ABCDE Method?",
    "category": "factual",
    "relevant_chunk_ids": [71, 72],
    "is_verified": False,
    "source": "gemini",
}

old_question = EvaluationQuestion.model_validate(
    old_question_data
)

assert old_question.review_status == "pending"

print("Backward compatibility passed.")


# Test 3: Verified question.

verified_question = EvaluationQuestion(
    question_id="TEST-002",
    query="What does eating the frog mean?",
    category="conceptual",
    relevant_chunk_ids=[20, 21],
    is_verified=True,
    source="manual",
    review_status="verified",
)

assert verified_question.is_verified is True
assert verified_question.review_status == "verified"

print("Verified question model passed.")


# Test 4: Dataset model.

dataset = EvaluationDataset(
    dataset_id="test-dataset",
    document_id="test-document",
    document_name="Test Document",
    questions=[question, verified_question],
)

assert len(dataset.questions) == 2

print("Dataset model passed.")

print("\nAll review model tests passed!")
