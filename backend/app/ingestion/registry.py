
import json
from pathlib import Path

from backend.app.ingestion.models import DocumentMetadata


PROJECT_ROOT = Path(__file__).resolve().parents[3]
REGISTRY_PATH = PROJECT_ROOT / "data" / "document_registry.json"


def load_documents() -> list[DocumentMetadata]:
    if not REGISTRY_PATH.exists():
        return []

    with REGISTRY_PATH.open("r", encoding="utf-8") as file:
        data = json.load(file)

    return [
        DocumentMetadata.model_validate(item)
        for item in data
    ]


def save_documents(documents: list[DocumentMetadata]) -> None:
    REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)

    data = [
        document.model_dump(mode="json")
        for document in documents
    ]

    with REGISTRY_PATH.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=4)


def add_document(document: DocumentMetadata) -> None:
    documents = load_documents()
    documents.append(document)
    save_documents(documents)


def delete_document(document_id: str) -> bool:
    """
    Remove a document from the registry.
    Returns True if the document existed.
    """
    documents = load_documents()

    updated_documents = [
        document
        for document in documents
        if document.document_id != document_id
    ]

    if len(updated_documents) == len(documents):
        return False

    save_documents(updated_documents)
    return True