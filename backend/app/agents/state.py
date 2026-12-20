from typing import Literal
from typing_extensions import TypedDict, Required


AgentIntent = Literal[
    "qa",
    "summarization",
    "comparison",
    "extraction",
]


class AgentState(TypedDict, total=False):

    query: Required[str]

    document_ids: list[str]
    history: list[dict]
    top_k: int

    requested_intent: AgentIntent
    intent: AgentIntent

    answer: str
    retrieval_query: str
    sources: list[dict]

    retrieved_chunks: list[dict]
    extracted_data: dict

    validation_passed: bool
    retry_count: int
    validation_error: str