
from typing import Literal

from pydantic import BaseModel, Field


QuestionCategory = Literal[
    "factual",
    "conceptual",
    "multi_hop",
    "unanswerable",
]


class EvaluationQuestion(BaseModel):
    question_id: str
    query: str = Field(min_length=3)

    category: QuestionCategory

    # Chunk indices considered relevant to this question.
    relevant_chunk_ids: list[int] = Field(default_factory=list)

    # True only after a human has reviewed the labels.
    is_verified: bool = False

    # Indicates whether the question came from Gemini or a user.
    source: Literal["gemini", "manual"] = "manual"


class EvaluationDataset(BaseModel):
    dataset_id: str
    document_id: str

    document_name: str

    questions: list[EvaluationQuestion] = Field(
        default_factory=list
    )

    version: int = 1
