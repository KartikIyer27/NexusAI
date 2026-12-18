import json
import os
import re

from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal

from pydantic import BaseModel, Field


# --------------------------------------------------
# Storage configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[3]

SUGGESTIONS_DIR = PROJECT_ROOT / "data" / "suggestions"


# --------------------------------------------------
# Status type
# --------------------------------------------------

SuggestionStatus = Literal[
    "pending",
    "processing",
    "completed",
    "failed",
]


# --------------------------------------------------
# Storage model
# --------------------------------------------------

class SuggestionRecord(BaseModel):

    document_id: str

    status: SuggestionStatus

    questions: list[str] = Field(
        default_factory=list
    )

    generated_at: datetime | None = None

    updated_at: datetime

    error: str | None = None


# --------------------------------------------------
# Resolve storage path
# --------------------------------------------------

def get_suggestion_path(
    document_id: str,
) -> Path:
    """
    Return a safe storage path for a document.
    """

    if not re.fullmatch(
        r"[A-Za-z0-9_-]+",
        document_id,
    ):
        raise ValueError(
            "Invalid document ID."
        )

    return SUGGESTIONS_DIR / f"{document_id}.json"


# --------------------------------------------------
# Save suggestions
# --------------------------------------------------

def save_suggestions(
    document_id: str,
    questions: list[str] | None = None,
    *,
    status: SuggestionStatus = "completed",
    error: str | None = None,
) -> SuggestionRecord:
    """
    Save a document's suggested questions
    and its current generation status.
    """

    suggestion_path = get_suggestion_path(
        document_id
    )

    questions = questions or []

    # Validate status and associated data.

    if status == "completed" and not questions:
        raise ValueError(
            "Completed suggestions must contain questions."
        )

    if status != "completed" and questions:
        raise ValueError(
            "Questions can only be saved with completed status."
        )

    if status == "failed" and not error:
        raise ValueError(
            "Failed suggestions must contain an error message."
        )

    if status != "failed" and error is not None:
        raise ValueError(
            "An error message requires failed status."
        )

    current_time = datetime.now(timezone.utc)

    record = SuggestionRecord(
        document_id=document_id,
        status=status,
        questions=questions,
        generated_at=(
            current_time
            if status == "completed"
            else None
        ),
        updated_at=current_time,
        error=error,
    )

    SUGGESTIONS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Serialize the Pydantic model.

    data = record.model_dump(mode="json")

    # Write to a temporary file first.

    temporary_path = None

    try:

        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=SUGGESTIONS_DIR,
            suffix=".tmp",
            delete=False,
        ) as temporary_file:

            temporary_path = Path(
                temporary_file.name
            )

            json.dump(
                data,
                temporary_file,
                indent=4,
                ensure_ascii=False,
            )

        # Atomically replace the destination file.

        os.replace(
            temporary_path,
            suggestion_path,
        )

    finally:

        if (
            temporary_path is not None
            and temporary_path.exists()
        ):
            temporary_path.unlink()

    return record


# --------------------------------------------------
# Load suggestions
# --------------------------------------------------

def load_suggestions(
    document_id: str,
) -> SuggestionRecord | None:
    """
    Load stored suggestions for a document.

    Return None if no suggestion record exists.
    """

    suggestion_path = get_suggestion_path(
        document_id
    )

    try:

        with suggestion_path.open(
            "r",
            encoding="utf-8",
        ) as file:

            data = json.load(file)

    except FileNotFoundError:

        return None

    return SuggestionRecord.model_validate(
        data
    )


# --------------------------------------------------
# Delete suggestions
# --------------------------------------------------

def delete_suggestions(
    document_id: str,
) -> bool:
    """
    Delete stored suggestions for a document.

    Return True if the file was deleted.
    Return False if the file did not exist.
    """

    suggestion_path = get_suggestion_path(
        document_id
    )

    try:

        suggestion_path.unlink()

    except FileNotFoundError:

        return False

    return True