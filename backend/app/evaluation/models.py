
from typing import Literal

from pydantic import BaseModel, Field


QuestionCategory = Literal[
    "factual",
    "conceptual",
    "multi_hop",
    "unanswerable",
]

QuestionSource = Literal[
    "gemini",
    "manual",
]

ReviewStatus = Literal[
    "pending",
    "verified",
    "rejected",
]


class EvaluationQuestion(BaseModel):
    question_id: str

    query: str = Field(min_length=3)

    category: QuestionCategory

    relevant_chunk_ids: list[int] = Field(
        default_factory=list
    )

    is_verified: bool = False

    source: QuestionSource = "manual"

    review_status: ReviewStatus = "pending"


class EvaluationDataset(BaseModel):
    dataset_id: str

    document_id: str

    document_name: str

    questions: list[EvaluationQuestion] = Field(
        default_factory=list
    )

    version: int = 1
