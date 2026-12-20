from fastapi import (
    APIRouter,
    BackgroundTasks,
    HTTPException,
    Response,
)

from backend.app.ingestion.postgres_storage import (
    load_postgres_documents as load_documents,
)

from backend.app.suggestions.question_service import (
    generate_and_store_suggestions,
)

from backend.app.suggestions.question_storage import (
    SuggestionRecord,
    load_suggestions,
    save_suggestions,
)


router = APIRouter(
    prefix="/documents",
    tags=["Suggestions"],
)


def validate_document(document_id: str) -> None:

    documents = load_documents()

    if not any(
        document.document_id == document_id
        for document in documents
    ):

        raise HTTPException(
            status_code=404,
            detail="Document not found.",
        )


@router.post(
    "/{document_id}/suggestions",
    response_model=SuggestionRecord,
    status_code=202,
)
def generate_suggestions_endpoint(
    document_id: str,
    background_tasks: BackgroundTasks,
    response: Response,
):

    validate_document(document_id)

    existing_record = load_suggestions(
        document_id
    )

    if existing_record is not None:

        if existing_record.status == "completed":

            response.status_code = 200

            return existing_record

        if existing_record.status in {
            "pending",
            "processing",
        }:

            return existing_record

    record = save_suggestions(
        document_id,
        status="pending",
    )

    background_tasks.add_task(
        generate_and_store_suggestions,
        document_id,
    )

    return record


@router.get(
    "/{document_id}/suggestions",
    response_model=SuggestionRecord,
)
def get_suggestions_endpoint(
    document_id: str,
):

    validate_document(document_id)

    record = load_suggestions(
        document_id
    )

    if record is None:

        raise HTTPException(
            status_code=404,
            detail="Suggestions have not been generated.",
        )

    return record