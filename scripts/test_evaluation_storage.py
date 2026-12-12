
from uuid import uuid4

from backend.app.evaluation.models import (
    EvaluationDataset,
    EvaluationQuestion,
)

from backend.app.evaluation.dataset_storage import (
    save_dataset,
    load_dataset,
    delete_dataset,
)


dataset_id = str(uuid4())

dataset = EvaluationDataset(
    dataset_id=dataset_id,
    document_id="test-document-001",
    document_name="Eat That Frog!",
    questions=[
        EvaluationQuestion(
            question_id="Q1",
            query="What is the 80/20 Rule?",
            category="factual",
            relevant_chunk_ids=[45, 46],
            is_verified=True,
            source="manual",
        ),
        EvaluationQuestion(
            question_id="Q2",
            query="How do I use ChatGPT?",
            category="unanswerable",
            relevant_chunk_ids=[],
            is_verified=True,
            source="manual",
        ),
    ],
)

# Save
saved_path = save_dataset(dataset)
print("Saved:", saved_path)

# Load
loaded_dataset = load_dataset(dataset_id)

print("\nLoaded dataset:")
print(loaded_dataset.model_dump_json(indent=4))

assert loaded_dataset.dataset_id == dataset_id
assert len(loaded_dataset.questions) == 2
assert loaded_dataset.questions[0].relevant_chunk_ids == [45, 46]

# Delete test dataset
delete_dataset(dataset_id)

print("\nStorage test passed!")
