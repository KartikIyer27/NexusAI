
from datetime import datetime, timezone

from pydantic import BaseModel, Field


class DocumentMetadata(BaseModel):
    document_id: str
    filename: str
    file_type: str
    size_bytes: int
    storage_path: str
    status: str = "uploaded"
    uploaded_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
