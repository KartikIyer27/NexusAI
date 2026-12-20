import psycopg

from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend.app.agents.workflow import generate_qa_answer
from backend.app.agents.workflow import run_agent
from backend.app.agents.state import AgentIntent

from backend.app.conversations.storage import (
    load_history,
    save_turn,
)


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

    query: str = Field(
        min_length=1,
        description="Question about uploaded documents",
    )

    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
    )

    document_id: str | None = Field(
        default=None,
        min_length=1,
    )

    history: list[ConversationMessage] = Field(
        default_factory=list,
        max_length=6,
    )

    persist_history: bool = False


@router.post("/answer")
def generate_document_answer(
    request: GenerationRequest,
):

    try:

        if request.persist_history:

            if not request.document_id:

                raise ValueError(
                    "document_id is required "
                    "for persistent conversations."
                )

            stored_history = load_history(
                request.document_id
            )

            history = [
                {
                    "role": message["role"],
                    "content": message["content"][:4000],
                }
                for message in stored_history[-6:]
            ]

        else:

            history = [
                message.model_dump()
                for message in request.history
            ]

        result = generate_qa_answer(
            query=request.query,
            top_k=request.top_k,
            document_id=request.document_id,
            history=history,
        )

        if request.persist_history:

            conversation_id = save_turn(
                document_id=request.document_id,
                query=request.query,
                answer=result["answer"],
                sources=result["sources"],
            )

            result["conversation_id"] = (
                conversation_id
            )

        return result

    except ValueError as exc:

        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except psycopg.Error as exc:

        raise HTTPException(
            status_code=503,
            detail="Conversation database unavailable.",
        ) from exc

    except RuntimeError as exc:

        raise HTTPException(
            status_code=503,
            detail=str(exc),
        ) from exc

class AgentRequest(BaseModel):

    query: str = Field(
        min_length=1,
        max_length=4000,
    )

    document_ids: list[str] = Field(
        min_length=1,
        max_length=5,
    )

    intent: AgentIntent | None = None

    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
    )

    history: list[ConversationMessage] = Field(
        default_factory=list,
        max_length=6,
    )

    persist_history: bool = False


@router.post("/agent")
def execute_agent(request: AgentRequest):

    try:

        document_ids = request.document_ids

        if any(
            not document_id.strip()
            for document_id in document_ids
        ):
            raise ValueError("Document IDs cannot be empty.")

        if len(set(document_ids)) != len(document_ids):
            raise ValueError("Duplicate document IDs.")

        if request.persist_history:

            if len(document_ids) != 1:

                raise ValueError(
                    "Persistent conversations currently "
                    "require exactly one document."
                )

            stored_history = load_history(
                document_ids[0]
            )

            history = [
                {
                    "role": message["role"],
                    "content": message["content"][:4000],
                }
                for message in stored_history[-6:]
            ]

        else:

            history = [
                message.model_dump()
                for message in request.history
            ]

        result = run_agent(
            query=request.query,
            document_ids=document_ids,
            intent=request.intent,
            top_k=request.top_k,
            history=history,
        )

        if (
            request.persist_history
            and result["validation_passed"]
        ):

            result["conversation_id"] = save_turn(
                document_id=document_ids[0],
                query=request.query,
                answer=result["answer"],
                sources=result["sources"],
            )

        return result

    except ValueError as exc:

        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except psycopg.Error as exc:

        raise HTTPException(
            status_code=503,
            detail="Database unavailable.",
        ) from exc

    except RuntimeError as exc:

        raise HTTPException(
            status_code=503,
            detail=str(exc),
        ) from exc