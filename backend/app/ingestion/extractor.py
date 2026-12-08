
from pathlib import Path

from pypdf import PdfReader


def extract_text(file_path: Path) -> str:
    """
    Extract text from a PDF, TXT, or Markdown file.
    Returns cleaned text.
    """
    extension = file_path.suffix.lower()

    if extension == ".pdf":
        reader = PdfReader(str(file_path))

        pages = []
        for page in reader.pages:
            page_text = page.extract_text() or ""
            pages.append(page_text)

        text = "\n".join(pages)

    elif extension in {".txt", ".md"}:
        text = file_path.read_text(encoding="utf-8", errors="replace")

    else:
        raise ValueError(f"Unsupported file type: {extension}")

    return clean_text(text)


def clean_text(text: str) -> str:
    """
    Normalize whitespace while preserving paragraph boundaries.
    """
    lines = [line.strip() for line in text.splitlines()]

    cleaned_lines = []
    previous_blank = False

    for line in lines:
        if not line:
            if not previous_blank:
                cleaned_lines.append("")
            previous_blank = True
        else:
            cleaned_lines.append(line)
            previous_blank = False

    return "\n".join(cleaned_lines).strip()

class TextChunk(BaseModel):
    document_id: str
    chunk_index: int
    text: str
    start_char: int
    end_char: int
