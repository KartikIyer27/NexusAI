from backend.app.agents.state import AgentState
from backend.app.generation.rag import generate_answer


def qa_agent(state: AgentState) -> dict:

    document_ids = state.get("document_ids", [])

    if len(document_ids) > 1:
        raise ValueError(
            "Question answering currently supports "
            "one selected document or global retrieval."
        )

    document_id = (
        document_ids[0]
        if document_ids
        else None
    )

    result = generate_answer(
        query=state["query"],
        top_k=state.get("top_k", 5),
        document_id=document_id,
        history=state.get("history", []),
    )

    return {
        "answer": result["answer"],
        "retrieval_query": result["retrieval_query"],
        "sources": result["sources"],
    }