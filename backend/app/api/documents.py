import logging

from pathlib import Path

import psycopg

from fastapi import (
    APIRouter,
    BackgroundTasks,
    File,
    HTTPException,
    UploadFile,
)

from backend.app.core.storage import (
    save_upload,
    save_extracted_text,
    delete_document_files,
)

from backend.app.ingestion.postgres_storage import (
    save_document_bundle,
    delete_document_bundle,
    load_postgres_documents,
    load_postgres_chunks,
)

from backend.app.ingestion.extractor import extract_text
from backend.app.ingestion.models import DocumentMetadata
from backend.app.ingestion.chunker import chunk_text
from backend.app.ingestion.embeddings import embed_texts

# Legacy cleanup only

from backend.app.ingestion.registry import delete_document
from backend.app.ingestion.chunk_storage import delete_chunks
from backend.app.ingestion.embedding_storage import delete_embeddings

from backend.app.suggestions.question_service import (
    generate_and_store_suggestions,
)

from backend.app.suggestions.question_storage import (
    save_suggestions,
    delete_suggestions,
)


logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/documents",
    tags=["Documents"],
)

ALLOWED_EXTENSIONS = {".pdf", ".txt", ".md"}

MAX_FILE_SIZE = 10 * 1024 * 1024


# --------------------------------------------------
# Upload document
# --------------------------------------------------

@router.post("/upload")
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
):

    if not file.filename:

        raise HTTPException(
            status_code=400,
            detail="Filename is missing.",
        )

    extension = Path(file.filename).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:

        raise HTTPException(
            status_code=400,
            detail="Unsupported file type. Upload PDF, TXT, or MD.",
        )

    content = await file.read(MAX_FILE_SIZE + 1)

    if not content:

        raise HTTPException(
            status_code=400,
            detail="Uploaded file is empty.",
        )

    if len(content) > MAX_FILE_SIZE:

        raise HTTPException(
            status_code=413,
            detail="File exceeds the 10 MB limit.",
        )

    document_id, file_path = save_upload(
        filename=file.filename,
        content=content,
    )

    # Extract document text.

    try:

        extracted_text = extract_text(file_path)

        if not extracted_text.strip():
            raise ValueError("No text could be extracted.")

    except Exception as exc:

        delete_document_files(document_id)

        raise HTTPException(
            status_code=422,
            detail=f"Could not extract document text: {exc}",
        ) from exc

    # Create chunks, embeddings and metadata.

    try:

        save_extracted_text(
            document_id=document_id,
            text=extracted_text,
        )

        chunks = chunk_text(
            text=extracted_text,
            document_id=document_id,
            chunk_size=1000,
            chunk_overlap=150,
        )

        chunk_texts = [
            chunk.text
            for chunk in chunks
        ]

        embeddings = embed_texts(chunk_texts)

        metadata = DocumentMetadata(
            document_id=document_id,
            filename=file.filename,
            file_type=extension.lstrip("."),
            size_bytes=len(content),
            storage_path=str(file_path),
            status="uploaded",
        )

        # Store everything in PostgreSQL.

        save_document_bundle(
            metadata=metadata,
            chunks=chunks,
            embeddings=embeddings,
        )

    except Exception as exc:

        logger.exception(
            "Document processing failed for %s",
            document_id,
        )

        try:
            delete_document_files(document_id)
        except Exception:
            logger.exception("Document cleanup failed.")

        raise HTTPException(
            status_code=503,
            detail="Unable to process and persist document.",
        ) from exc

    # Schedule suggested-question generation.

    suggestions_status = "pending"

    try:

        save_suggestions(
            document_id,
            status="pending",
        )

        background_tasks.add_task(
            generate_and_store_suggestions,
            document_id,
        )

    except Exception:

        logger.exception(
            "Could not schedule suggestions for %s",
            document_id,
        )

        suggestions_status = "failed"

    return {
        "document_id": document_id,
        "filename": file.filename,
        "size_bytes": len(content),
        "extracted_text_length": len(extracted_text),
        "extraction_status": "completed",
        "status": "uploaded",
        "chunk_count": len(chunks),
        "chunking_status": "completed",
        "embedding_count": len(embeddings),
        "embedding_status": "completed",
        "suggestions_status": suggestions_status,
    }


# --------------------------------------------------
# List documents
# --------------------------------------------------

@router.get("/")
def list_documents():

    try:

        documents = load_postgres_documents()

        return {
            "total": len(documents),
            "documents": [
                document.model_dump(mode="json")
                for document in documents
            ],
        }

    except psycopg.Error as exc:

        raise HTTPException(
            status_code=503,
            detail="Document database unavailable.",
        ) from exc


# --------------------------------------------------
# Retrieve document chunks
# --------------------------------------------------

@router.get("/{document_id}/chunks")
def get_document_chunks(document_id: str):

    try:

        chunks = load_postgres_chunks(document_id)

    except psycopg.Error as exc:

        raise HTTPException(
            status_code=503,
            detail="Document database unavailable.",
        ) from exc

    if not chunks:

        raise HTTPException(
            status_code=404,
            detail="No chunks found for this document.",
        )

    return {
        "document_id": document_id,
        "total_chunks": len(chunks),
        "chunks": [
            chunk.model_dump(mode="json")
            for chunk in chunks
        ],
    }


# --------------------------------------------------
# Delete document
# --------------------------------------------------

@router.delete("/{document_id}")
def delete_document_endpoint(document_id: str):

    try:

        deleted = delete_document_bundle(
            document_id
        )

    except psycopg.Error as exc:

        raise HTTPException(
            status_code=503,
            detail="Unable to delete document from PostgreSQL.",
        ) from exc

    if not deleted:

        raise HTTPException(
            status_code=404,
            detail="Document not found.",
        )

    # Delete original and extracted files.

    delete_document_files(document_id)

    # Remove any remaining legacy JSON data.

    delete_chunks(document_id)
    delete_embeddings(document_id)
    delete_document(document_id)

    # Remove suggested questions.

    delete_suggestions(document_id)

    return {
        "document_id": document_id,
        "message": "Document and associated files deleted successfully.",
    }