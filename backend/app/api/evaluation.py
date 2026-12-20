
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend.app.evaluation.models import QuestionCategory

from backend.app.evaluation.comparison_service import (
    compare_evaluation_methods,
)

from backend.app.evaluation.dataset_service import (
    create_evaluation_dataset,
    add_generated_questions,
    add_manual_question,
    get_evaluation_dataset,
)

from backend.app.evaluation.review_service import (
    update_question,
    verify_question,
    reject_question,
)

from backend.app.evaluation.summary_service import (
    get_dataset_summary,
)

from backend.app.ingestion.postgres_storage import (
    load_postgres_documents as load_documents,
)


router = APIRouter(
    prefix="/evaluation",
    tags=["Evaluation"],
)


# --------------------------------------------------
# Request models
# --------------------------------------------------


class CreateDatasetRequest(BaseModel):
    document_id: str = Field(min_length=1)


class GenerateQuestionsRequest(BaseModel):
    questions_per_category: int = Field(
        default=2,
        ge=1,
        le=10,
    )


class AddManualQuestionRequest(BaseModel):
    query: str = Field(min_length=3)

    category: QuestionCategory

    relevant_chunk_ids: list[int] = Field(
        default_factory=list
    )


class UpdateQuestionRequest(BaseModel):
    query: str | None = Field(
        default=None,
        min_length=3,
    )

    category: QuestionCategory | None = None

    relevant_chunk_ids: list[int] | None = None


# --------------------------------------------------
# Helper: Convert service errors into HTTP responses
# --------------------------------------------------


def handle_service_error(exc: Exception):
    message = str(exc)

    if isinstance(exc, FileNotFoundError):
        raise HTTPException(
            status_code=404,
            detail=message,
        ) from exc

    if isinstance(exc, ValueError):
        status_code = (
            404 if "not found" in message.lower() else 400
        )

        raise HTTPException(
            status_code=status_code,
            detail=message,
        ) from exc

    if isinstance(exc, RuntimeError):
        raise HTTPException(
            status_code=503,
            detail=message,
        ) from exc

    raise HTTPException(
        status_code=500,
        detail="An unexpected evaluation error occurred.",
    ) from exc


# --------------------------------------------------
# 1. Create evaluation dataset
# --------------------------------------------------


@router.post("/datasets")
def create_dataset(request: CreateDatasetRequest):

    try:
        documents = load_documents()

        document = next(
            (
                item
                for item in documents
                if item.document_id == request.document_id
            ),
            None,
        )

        if document is None:
            raise HTTPException(
                status_code=404,
                detail="Document not found.",
            )

        dataset = create_evaluation_dataset(
            document_id=document.document_id,
            document_name=document.filename,
        )

        return {
            "message": "Evaluation dataset created successfully.",
            "dataset": dataset.model_dump(mode="json"),
        }

    except HTTPException:
        raise

    except Exception as exc:
        handle_service_error(exc)


# --------------------------------------------------
# 2. Generate Gemini questions
# --------------------------------------------------


@router.post("/datasets/{dataset_id}/generate")
def generate_questions(
    dataset_id: str,
    request: GenerateQuestionsRequest,
):

    try:
        dataset = add_generated_questions(
            dataset_id=dataset_id,
            questions_per_category=request.questions_per_category,
        )

        return {
            "message": "Evaluation questions generated successfully.",
            "dataset": dataset.model_dump(mode="json"),
        }

    except Exception as exc:
        handle_service_error(exc)


# --------------------------------------------------
# 3. Add manual question
# --------------------------------------------------


@router.post("/datasets/{dataset_id}/questions")
def add_question(
    dataset_id: str,
    request: AddManualQuestionRequest,
):

    try:
        dataset = add_manual_question(
            dataset_id=dataset_id,
            query=request.query,
            category=request.category,
            relevant_chunk_ids=request.relevant_chunk_ids,
        )

        return {
            "message": "Manual question added successfully.",
            "dataset": dataset.model_dump(mode="json"),
        }

    except Exception as exc:
        handle_service_error(exc)


# --------------------------------------------------
# 4. Retrieve evaluation dataset
# --------------------------------------------------


@router.get("/datasets/{dataset_id}")
def get_dataset(dataset_id: str):

    try:
        dataset = get_evaluation_dataset(dataset_id)

        return dataset.model_dump(mode="json")

    except Exception as exc:
        handle_service_error(exc)


# --------------------------------------------------
# 5. Dataset summary
# --------------------------------------------------


@router.get("/datasets/{dataset_id}/summary")
def dataset_summary(dataset_id: str):

    try:
        return get_dataset_summary(dataset_id)

    except Exception as exc:
        handle_service_error(exc)

# --------------------------------------------------
# 6. Compare retrieval methods
# --------------------------------------------------


@router.get("/datasets/{dataset_id}/compare")
def compare_methods(
    dataset_id: str,
    top_k: int = 5,
):

    try:
        return compare_evaluation_methods(
            dataset_id=dataset_id,
            top_k=top_k,
        )

    except Exception as exc:
        handle_service_error(exc)

# --------------------------------------------------
# 7. Update question
# --------------------------------------------------


@router.patch(
    "/datasets/{dataset_id}/questions/{question_id}"
)
def edit_question(
    dataset_id: str,
    question_id: str,
    request: UpdateQuestionRequest,
):

    try:
        dataset = update_question(
            dataset_id=dataset_id,
            question_id=question_id,
            query=request.query,
            category=request.category,
            relevant_chunk_ids=request.relevant_chunk_ids,
        )

        return {
            "message": "Question updated successfully.",
            "dataset": dataset.model_dump(mode="json"),
        }

    except Exception as exc:
        handle_service_error(exc)


# --------------------------------------------------
# 8. Verify question
# --------------------------------------------------


@router.post(
    "/datasets/{dataset_id}/questions/{question_id}/verify"
)
def approve_question(
    dataset_id: str,
    question_id: str,
):

    try:
        dataset = verify_question(
            dataset_id=dataset_id,
            question_id=question_id,
        )

        return {
            "message": "Question verified successfully.",
            "question_id": question_id,
            "review_status": "verified",
            "dataset_version": dataset.version,
        }

    except Exception as exc:
        handle_service_error(exc)


# --------------------------------------------------
# 9. Reject question
# --------------------------------------------------


@router.post(
    "/datasets/{dataset_id}/questions/{question_id}/reject"
)
def reject_evaluation_question(
    dataset_id: str,
    question_id: str,
):

    try:
        dataset = reject_question(
            dataset_id=dataset_id,
            question_id=question_id,
        )

        return {
            "message": "Question rejected successfully.",
            "question_id": question_id,
            "review_status": "rejected",
            "dataset_version": dataset.version,
        }

    except Exception as exc:
        handle_service_error(exc)
