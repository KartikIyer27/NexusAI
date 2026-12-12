
from backend.app.evaluation.dataset_service import (
    create_evaluation_dataset,
    add_generated_questions,
    add_manual_question,
    get_evaluation_dataset,
)

from backend.app.evaluation.dataset_storage import delete_dataset


# Replace this with your actual document ID.
DOCUMENT_ID = "4468c3d8-fe42-4f2c-9047-b7f401dd150f"
DOCUMENT_NAME = "Eat That Frog!"


dataset_id = None

try:
    # -----------------------------------------
    # 1. Create an evaluation dataset
    # -----------------------------------------

    dataset = create_evaluation_dataset(
        document_id=DOCUMENT_ID,
        document_name=DOCUMENT_NAME,
    )

    dataset_id = dataset.dataset_id

    print("Dataset created:", dataset_id)
    print("Initial questions:", len(dataset.questions))

    # -----------------------------------------
    # 2. Generate Gemini questions
    # -----------------------------------------

    dataset = add_generated_questions(
        dataset_id=dataset_id,
        questions_per_category=2,
    )

    print("\nAfter Gemini generation:")
    print("Total questions:", len(dataset.questions))

    # -----------------------------------------
    # 3. Add a manual question
    # -----------------------------------------

    dataset = add_manual_question(
        dataset_id=dataset_id,
        query="What are the three Ds of new habit formation?",
        category="factual",
        relevant_chunk_ids=[],
    )

    print("\nAfter adding manual question:")
    print("Total questions:", len(dataset.questions))

    # -----------------------------------------
    # 4. Retrieve the saved dataset
    # -----------------------------------------

    loaded_dataset = get_evaluation_dataset(dataset_id)

    print("\nRetrieved dataset:")
    print("Dataset ID:", loaded_dataset.dataset_id)
    print("Document:", loaded_dataset.document_name)
    print("Version:", loaded_dataset.version)

    print("\nQuestions:")

    for question in loaded_dataset.questions:
        print("-" * 60)
        print("ID:", question.question_id)
        print("Query:", question.query)
        print("Category:", question.category)
        print("Source:", question.source)
        print("Verified:", question.is_verified)
        print("Relevant chunks:", question.relevant_chunk_ids)

    # -----------------------------------------
    # 5. Assertions
    # -----------------------------------------

    assert len(loaded_dataset.questions) >= 9

    generated_count = sum(
        q.source == "gemini"
        for q in loaded_dataset.questions
    )

    manual_count = sum(
        q.source == "manual"
        for q in loaded_dataset.questions
    )

    assert generated_count >= 1
    assert manual_count == 1

    assert all(
        not q.is_verified
        for q in loaded_dataset.questions
    )

    print("\nDataset service test passed!")

# finally:
#     # -----------------------------------------
#     # 6. Clean up test dataset
#     # -----------------------------------------

#     if dataset_id:
#         delete_dataset(dataset_id)
#         print("\nTemporary test dataset deleted.")

except Exception:
    print("\nTest failed. Keeping the dataset for inspection.")
    raise

else:
    if dataset_id:
        delete_dataset(dataset_id)
        print("\nTemporary test dataset deleted.")