from pathlib import Path
import psycopg
from fastapi import APIRouter, File, HTTPException, UploadFile
from backend.app.core.storage import (
    save_upload,
    save_extracted_text,
)
from backend.app.ingestion.postgres_storage import (
    save_document_bundle,
    delete_document_bundle,
)
from backend.app.ingestion.extractor import extract_text
from backend.app.ingestion.models import DocumentMetadata
from backend.app.ingestion.registry import add_document, load_documents
from backend.app.ingestion.chunker import chunk_text
from backend.app.ingestion.chunk_storage import save_chunks
from backend.app.ingestion.chunk_storage import load_chunks

from backend.app.core.storage import delete_document_files
from backend.app.ingestion.chunk_storage import delete_chunks
from backend.app.ingestion.registry import delete_document
from backend.app.ingestion.embeddings import embed_texts
from backend.app.ingestion.embedding_storage import (
    save_embeddings,
    delete_embeddings,
)

import logging

from fastapi import BackgroundTasks

from backend.app.suggestions.question_service import (
    generate_and_store_suggestions,
)

from backend.app.suggestions.question_storage import (
    save_suggestions,
    delete_suggestions,
)


router = APIRouter(
    prefix="/documents",
    tags=["Documents"],
)

ALLOWED_EXTENSIONS = {".pdf", ".txt", ".md"}
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB


@router.post("/upload")
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
):
    """
    Upload a document, extract its text, and register its metadata.
    """

    # Validate filename
    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="Filename is missing.",
        )

    # Validate file extension
    extension = Path(file.filename).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file type. Upload PDF, TXT, or MD.",
        )

    # Read uploaded file
    content = await file.read()

    # Validate empty file
    if not content:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is empty.",
        )

    # Validate file size
    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="File exceeds the 10 MB limit.",
        )

    # Save original uploaded file
    document_id, file_path = save_upload(
        filename=file.filename,
        content=content,
    )

    # Extract text from the uploaded document
    try:
        extracted_text = extract_text(file_path)

    except Exception as exc:
        raise HTTPException(
            status_code=422,
            detail=f"Could not extract text from document: {str(exc)}",
        ) from exc

    # Validate extracted content
    if not extracted_text.strip():
        raise HTTPException(
            status_code=422,
            detail=(
                "No text could be extracted from this document. "
                "It may be a scanned PDF requiring OCR."
            ),
        )

    # Save extracted text separately
    save_extracted_text(
        document_id=document_id,
        text=extracted_text,
    )


    # Split extracted text into chunks
    chunks = chunk_text(
        text=extracted_text,
        document_id=document_id,
        chunk_size=1000,
        chunk_overlap=150,
    )

    # Save chunks locally
    save_chunks(
        document_id=document_id,
        chunks=chunks,
    )

    # Generate an embedding for every chunk
    chunk_texts = [chunk.text for chunk in chunks]

    embeddings = embed_texts(chunk_texts)

    # Save embeddings for this document
    save_embeddings(
        document_id=document_id,
        embeddings=embeddings,
    )


    # Create document metadata
    metadata = DocumentMetadata(
        document_id=document_id,
        filename=file.filename,
        file_type=extension.lstrip("."),
        size_bytes=len(content),
        storage_path=str(file_path),
        status="uploaded",
    )

    # Register document metadata
    postgres_saved = False

    try:

        save_document_bundle(
            metadata=metadata,
            chunks=chunks,
            embeddings=embeddings,
        )

        postgres_saved = True

        add_document(metadata)

    except Exception as exc:

        logging.getLogger(__name__).exception(
            "Document persistence failed for %s",
            document_id,
        )

        try:

            if postgres_saved:
                delete_document_bundle(document_id)

            delete_document_files(document_id)
            delete_chunks(document_id)
            delete_embeddings(document_id)

        except Exception:

            logging.getLogger(__name__).exception(
                "Document cleanup failed for %s",
                document_id,
            )

        raise HTTPException(
            status_code=503,
            detail="Unable to persist document.",
        ) from exc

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

        logging.getLogger(__name__).exception(
            "Could not schedule suggestion generation for %s",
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


@router.get("/")
def list_documents():
    """
    Return metadata for all registered documents.
    """

    documents = load_documents()

    return {
        "total": len(documents),
        "documents": [
            document.model_dump(mode="json")
            for document in documents
        ],
    }

@router.get("/{document_id}/chunks")
def get_document_chunks(document_id: str):
    """
    Return chunks for a specific document.
    """

    chunks = load_chunks(document_id)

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

@router.delete("/{document_id}")
def delete_document_endpoint(document_id: str):

    documents = load_documents()

    document_exists = any(
        document.document_id == document_id
        for document in documents
    )

    if not document_exists:

        raise HTTPException(
            status_code=404,
            detail="Document not found.",
        )

    # Delete PostgreSQL document and conversation.

    try:

        delete_document_bundle(document_id)

    except psycopg.Error as exc:

        raise HTTPException(
            status_code=503,
            detail="Unable to delete document from PostgreSQL.",
        ) from exc

    # Delete filesystem and JSON data.

    delete_document_files(document_id)
    delete_chunks(document_id)
    delete_embeddings(document_id)

    # Remove registry and suggestions.

    delete_document(document_id)
    delete_suggestions(document_id)

    return {
        "document_id": document_id,
        "message": "Document and associated files deleted successfully.",
    }