import psycopg

from fastapi import APIRouter, HTTPException

from backend.app.ingestion.postgres_storage import (
    load_postgres_documents as load_documents,
)
from backend.app.conversations.storage import (
    load_history,
    clear_history,
)


router = APIRouter(
    prefix="/documents",
    tags=["Conversations"],
)


def validate_document(document_id: str):

    if not any(
        document.document_id == document_id
        for document in load_documents()
    ):
        raise HTTPException(
            status_code=404,
            detail="Document not found.",
        )


@router.get("/{document_id}/conversation")
def get_conversation(document_id: str):

    validate_document(document_id)

    try:

        messages = load_history(document_id)

        return {
            "document_id": document_id,
            "total_messages": len(messages),
            "messages": messages,
        }

    except psycopg.Error as exc:

        raise HTTPException(
            status_code=503,
            detail="Conversation database unavailable.",
        ) from exc


@router.delete("/{document_id}/conversation")
def delete_conversation(document_id: str):

    validate_document(document_id)

    try:

        clear_history(document_id)

        return {
            "document_id": document_id,
            "message": "Conversation cleared successfully.",
        }

    except psycopg.Error as exc:

        raise HTTPException(
            status_code=503,
            detail="Conversation database unavailable.",
        ) from exc