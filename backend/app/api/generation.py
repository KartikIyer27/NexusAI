
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend.app.generation.rag import generate_answer


router = APIRouter(
    prefix="/generation",
    tags=["Generation"],
)


class GenerationRequest(BaseModel):
    document_id: str | None = Field(
        default=None,
        min_length=1,
        description="Document to query",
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
