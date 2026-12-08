
from pathlib import Path
from uuid import uuid4


PROJECT_ROOT = Path(__file__).resolve().parents[3]
UPLOAD_DIR = PROJECT_ROOT / "data" / "uploads"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


def save_upload(filename: str, content: bytes) -> tuple[str, Path]:
    """
    Save a file using a generated ID rather than its original filename.

    Returns:
        document_id: Unique identifier for the uploaded document.
        file_path: Absolute path of the saved file.
    """
    document_id = str(uuid4())
    extension = Path(filename).suffix.lower()

    stored_filename = f"{document_id}{extension}"
    file_path = UPLOAD_DIR / stored_filename

    file_path.write_bytes(content)

    return document_id, file_path

def save_extracted_text(document_id: str, text: str) -> Path:
    extracted_dir = PROJECT_ROOT / "data" / "extracted"
    extracted_dir.mkdir(parents=True, exist_ok=True)

    text_path = extracted_dir / f"{document_id}.txt"
    text_path.write_text(text, encoding="utf-8")

    return text_path
