from typing import Literal
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend.app.generation.rag import generate_answer


router = APIRouter(
    prefix="/generation",
    tags=["Generation"],
)
class ConversationMessage(BaseModel):

    role: Literal["user", "assistant"]

    content: str = Field(
        min_length=1,
        max_length=4000,
    )

class GenerationRequest(BaseModel):
    document_id: str | None = Field(
        default=None,
        min_length=1,
        description="Document to query",
    )

    history: list[ConversationMessage] = Field(
        default_factory=list,
        max_length=6,
    )
    
    query: str = Field(
        min_length=1,
        description="Question about uploaded documents",
    )

    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Number of chunks to retrieve",
    )


@router.post("/answer")
def generate_document_answer(
    request: GenerationRequest,
):
    try:
        result = generate_answer(
            query=request.query,
            top_k=request.top_k,
            document_id=request.document_id,
            history=[
                message.model_dump()
                for message in request.history
            ],
        )

        return result

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except RuntimeError as exc:
        raise HTTPException(
            status_code=503,
            detail=str(exc),
        ) from exc
