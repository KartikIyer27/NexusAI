
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]

EMBEDDING_DIR = PROJECT_ROOT / "data" / "embeddings"
EMBEDDING_DIR.mkdir(parents=True, exist_ok=True)


def save_embeddings(
    document_id: str,
    embeddings: list[list[float]],
) -> Path:
    """
    Save embeddings for a document as a JSON file.
    """
    embedding_path = EMBEDDING_DIR / f"{document_id}.json"

    data = {
        "document_id": document_id,
        "embedding_dimension": 384,
        "embedding_count": len(embeddings),
        "embeddings": embeddings,
    }

    embedding_path.write_text(
        json.dumps(data),
        encoding="utf-8",
    )

    return embedding_path


def load_embeddings(document_id: str) -> list[list[float]]:
    """
    Load embeddings for a document.
    """
    embedding_path = EMBEDDING_DIR / f"{document_id}.json"

    if not embedding_path.exists():
        return []

    data = json.loads(
        embedding_path.read_text(encoding="utf-8")
    )

    return data["embeddings"]


def delete_embeddings(document_id: str) -> None:
    """
    Delete embeddings associated with a document.
    """
    embedding_path = EMBEDDING_DIR / f"{document_id}.json"

    if embedding_path.exists():
        embedding_path.unlink()
