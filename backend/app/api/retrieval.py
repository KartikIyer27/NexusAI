
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend.app.retrieval.search import retrieve


router = APIRouter(
    prefix="/retrieval",
    tags=["Retrieval"],
)


class RetrievalRequest(BaseModel):
    query: str = Field(
        min_length=1,
        description="Question or search query",
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Maximum number of chunks to return",
    )
    min_score: float | None = Field(
        default=None,
        ge=-1.0,
        le=1.0,
        description="Optional minimum cosine similarity",
    )


@router.post("/search")
def search_documents(request: RetrievalRequest):
    try:
        results = retrieve(
            query=request.query,
            top_k=request.top_k,
            min_score=request.min_score,
        )

        return {
            "query": request.query,
            "total_results": len(results),
            "results": results,
        }

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc
