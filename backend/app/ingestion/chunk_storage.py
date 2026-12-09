
import json
from pathlib import Path

from backend.app.ingestion.models import TextChunk


PROJECT_ROOT = Path(__file__).resolve().parents[3]
CHUNKS_DIR = PROJECT_ROOT / "data" / "chunks"


def save_chunks(
    document_id: str,
    chunks: list[TextChunk],
) -> Path:
    """
    Save chunks for a document as a JSON file.
    """

    CHUNKS_DIR.mkdir(parents=True, exist_ok=True)

    chunk_path = CHUNKS_DIR / f"{document_id}.json"

    chunk_data = [
        chunk.model_dump(mode="json")
        for chunk in chunks
    ]

    with chunk_path.open("w", encoding="utf-8") as file:
        json.dump(chunk_data, file, indent=4, ensure_ascii=False)

    return chunk_path


def load_chunks(document_id: str) -> list[TextChunk]:
    """
    Load chunks belonging to a document.
    """

    chunk_path = CHUNKS_DIR / f"{document_id}.json"

    if not chunk_path.exists():
        return []

    with chunk_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    return [
        TextChunk.model_validate(item)
        for item in data
    ]

def delete_chunks(document_id: str) -> None:
    """
    Delete the stored chunks for a document.
    """
    chunk_path = CHUNKS_DIR / f"{document_id}.json"

    if chunk_path.exists():
        chunk_path.unlink()