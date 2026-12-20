from unittest.mock import patch
from uuid import uuid4

from backend.app.evaluation.dataset_service import (
    create_evaluation_dataset,
    add_manual_question,
    get_evaluation_dataset,
)

from backend.app.evaluation.review_service import (
    update_question,
    verify_question,
    reject_question,
)

from backend.app.evaluation.dataset_storage import (
    delete_dataset,
)

from backend.app.ingestion.chunk_storage import (
    save_chunks,
    load_chunks,
    delete_chunks,
)

from backend.app.ingestion.models import TextChunk


@patch(
    "backend.app.evaluation.review_service.load_chunks",
    new=load_chunks,
)
def run_tests():

    document_id = f"test_document_{uuid4().hex[:8]}"
    dataset_id = None

    print("\nStarting review service tests...\n")

    try:
        # --------------------------------------------------
        # 1. Create temporary source chunks
        # --------------------------------------------------

        test_chunks = [
            TextChunk(
                document_id=document_id,
                chunk_index=i,
                text=f"This is test chunk number {i}.",
                start_char=i * 100,
                end_char=(i * 100) + 50,
            )
            for i in range(50)
        ]

        save_chunks(
            document_id=document_id,
            chunks=test_chunks,
        )

        print("PASS: Temporary source chunks created.")

        # --------------------------------------------------
        # 2. Create evaluation dataset
        # --------------------------------------------------

        dataset = create_evaluation_dataset(
            document_id=document_id,
            document_name="Temporary Review Test Document",
        )

        dataset_id = dataset.dataset_id

        print("PASS: Evaluation dataset created.")

        # --------------------------------------------------
        # 3. Add a factual question
        # --------------------------------------------------

        dataset = add_manual_question(
            dataset_id=dataset_id,
            query="What is the main idea of this document?",
            category="factual",
            relevant_chunk_ids=[10],
        )

        factual_question = dataset.questions[-1]
        factual_question_id = factual_question.question_id

        print("PASS: Factual question added.")

        # --------------------------------------------------
        # 4. Update factual question
        # --------------------------------------------------

        dataset = update_question(
            dataset_id=dataset_id,
            question_id=factual_question_id,
            query="What is the central idea of this document?",
            category="factual",
            relevant_chunk_ids=[45, 46, 47],
        )

        updated_question = next(
            q for q in dataset.questions
            if q.question_id == factual_question_id
        )

        assert updated_question.query == (
            "What is the central idea of this document?"
        )

        assert updated_question.relevant_chunk_ids == [
            45, 46, 47
        ]

        assert updated_question.review_status == "pending"
        assert updated_question.is_verified is False

        print("PASS: Factual question updated.")

        # --------------------------------------------------
        # 5. Verify factual question
        # --------------------------------------------------

        dataset = verify_question(
            dataset_id=dataset_id,
            question_id=factual_question_id,
        )

        verified_question = next(
            q for q in dataset.questions
            if q.question_id == factual_question_id
        )

        assert verified_question.review_status == "verified"
        assert verified_question.is_verified is True

        print("PASS: Factual question verified.")

        # --------------------------------------------------
        # 6. Add and verify a multi-hop question
        # --------------------------------------------------

        dataset = add_manual_question(
            dataset_id=dataset_id,
            query="How are the two concepts discussed together?",
            category="multi_hop",
            relevant_chunk_ids=[10, 20],
        )

        multi_hop_question = dataset.questions[-1]
        multi_hop_question_id = multi_hop_question.question_id

        dataset = verify_question(
            dataset_id=dataset_id,
            question_id=multi_hop_question_id,
        )

        multi_hop_question = next(
            q for q in dataset.questions
            if q.question_id == multi_hop_question_id
        )

        assert multi_hop_question.review_status == "verified"

        print("PASS: Multi-hop question verified.")

        # --------------------------------------------------
        # 7. Reject a conceptual question
        # --------------------------------------------------

        dataset = add_manual_question(
            dataset_id=dataset_id,
            query="Explain the main concept discussed.",
            category="conceptual",
            relevant_chunk_ids=[15],
        )

        conceptual_question = dataset.questions[-1]
        conceptual_question_id = conceptual_question.question_id

        dataset = reject_question(
            dataset_id=dataset_id,
            question_id=conceptual_question_id,
        )

        conceptual_question = next(
            q for q in dataset.questions
            if q.question_id == conceptual_question_id
        )

        assert conceptual_question.review_status == "rejected"
        assert conceptual_question.is_verified is False

        print("PASS: Conceptual question rejected.")

        # --------------------------------------------------
        # 8. Verify an unanswerable question
        # --------------------------------------------------

        dataset = add_manual_question(
            dataset_id=dataset_id,
            query="What is the author's favourite colour?",
            category="unanswerable",
            relevant_chunk_ids=[],
        )

        unanswerable_question = dataset.questions[-1]
        unanswerable_question_id = (
            unanswerable_question.question_id
        )

        dataset = verify_question(
            dataset_id=dataset_id,
            question_id=unanswerable_question_id,
        )

        unanswerable_question = next(
            q for q in dataset.questions
            if q.question_id == unanswerable_question_id
        )

        assert unanswerable_question.review_status == "verified"
        assert unanswerable_question.relevant_chunk_ids == []

        print("PASS: Unanswerable question verified.")

        # --------------------------------------------------
        # 9. Invalid: multi-hop with only one evidence chunk
        # --------------------------------------------------

        dataset = add_manual_question(
            dataset_id=dataset_id,
            query="How are two concepts connected?",
            category="multi_hop",
            relevant_chunk_ids=[10],
        )

        invalid_multi_hop = dataset.questions[-1]

        try:
            verify_question(
                dataset_id=dataset_id,
                question_id=invalid_multi_hop.question_id,
            )
            raise AssertionError(
                "Multi-hop question with one chunk was accepted."
            )

        except ValueError as exc:
            assert "two distinct" in str(exc).lower()

        print("PASS: Multi-hop question with one chunk rejected.")

        # --------------------------------------------------
        # 10. Invalid: non-existent chunk ID
        # --------------------------------------------------

        try:
            update_question(
                dataset_id=dataset_id,
                question_id=factual_question_id,
                relevant_chunk_ids=[999],
            )
            raise AssertionError(
                "Non-existent chunk ID was accepted."
            )

        except ValueError as exc:
            assert "invalid chunk ids" in str(exc).lower()

        print("PASS: Non-existent chunk ID rejected.")

        # --------------------------------------------------
        # 11. Invalid: unanswerable question with evidence
        # --------------------------------------------------

        try:
            update_question(
                dataset_id=dataset_id,
                question_id=unanswerable_question_id,
                relevant_chunk_ids=[10],
            )

            # Updating alone permits evidence to be entered.
            # Verification must reject this incorrect label.
            verify_question(
                dataset_id=dataset_id,
                question_id=unanswerable_question_id,
            )

            raise AssertionError(
                "Unanswerable question with evidence was verified."
            )

        except ValueError as exc:
            assert "cannot have" in str(exc).lower()

        print("PASS: Unanswerable question with evidence rejected.")

        # --------------------------------------------------
        # 12. Invalid: negative chunk ID
        # --------------------------------------------------

        try:
            update_question(
                dataset_id=dataset_id,
                question_id=factual_question_id,
                relevant_chunk_ids=[-1],
            )

            raise AssertionError(
                "Negative chunk ID was accepted."
            )

        except ValueError as exc:
            assert "negative" in str(exc).lower()

        print("PASS: Negative chunk ID rejected.")

        # --------------------------------------------------
        # 13. Duplicate chunk IDs are removed
        # --------------------------------------------------

        dataset = update_question(
            dataset_id=dataset_id,
            question_id=factual_question_id,
            relevant_chunk_ids=[10, 10, 20, 20],
        )

        updated_question = next(
            q for q in dataset.questions
            if q.question_id == factual_question_id
        )

        assert updated_question.relevant_chunk_ids == [10, 20]

        print("PASS: Duplicate chunk IDs removed.")

        # --------------------------------------------------
        # 14. Check dataset persistence
        # --------------------------------------------------

        loaded_dataset = get_evaluation_dataset(dataset_id)

        assert loaded_dataset.dataset_id == dataset_id
        assert len(loaded_dataset.questions) == 5

        print("PASS: Evaluation dataset persistence verified.")

        print("\nAll review service tests passed!")

    finally:

        # --------------------------------------------------
        # 15. Cleanup temporary resources
        # --------------------------------------------------

        if dataset_id is not None:
            delete_dataset(dataset_id)

        delete_chunks(document_id)

        print("Temporary dataset and chunks deleted.")


if __name__ == "__main__":
    run_tests()
