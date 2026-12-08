
from pathlib import Path


from fastapi import APIRouter, File, HTTPException, UploadFile

from backend.app.core.storage import save_upload
from backend.app.ingestion.models import DocumentMetadata
from backend.app.ingestion.registry import add_document, load_documents

router = APIRouter(prefix="/documents", tags=["Documents"])

ALLOWED_EXTENSIONS = {".pdf", ".txt", ".md"}
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB


@router.post("/upload")
async def upload_document(file: UploadFile = File(...)):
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

    content = await file.read()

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
    metadata = DocumentMetadata(
    document_id=document_id,
    filename=file.filename,
    file_type=extension.lstrip("."),
    size_bytes=len(content),
    storage_path=str(file_path),
    )

    add_document(metadata)

    return {
    "document_id": document_id,
    "filename": file.filename,
    "size_bytes": len(content),
    "status": "uploaded",
    }

@router.get("/")
def list_documents():
    documents = load_documents()

    return {
        "total": len(documents),
        "documents": [
            document.model_dump(mode="json")
            for document in documents
        ],
    }