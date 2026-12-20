from backend.app.agents.graph import build_graph
from backend.app.agents.qa_agent import qa_agent
from backend.app.agents.state import AgentState
from backend.app.agents.summary_agent import summary_agent
from backend.app.agents.comparison_agent import comparison_agent
from backend.app.agents.extraction_agent import extraction_agent
from backend.app.agents.state import AgentIntent

def unavailable_agent(state: AgentState) -> dict:

    raise RuntimeError(
        f"The {state['intent']} agent is not implemented yet."
    )


agent_graph = build_graph(
    {
        "qa": qa_agent,
        "summarization": summary_agent,
        "comparison": comparison_agent,
        "extraction": extraction_agent,
    }
)


def generate_qa_answer(
    query: str,
    top_k: int = 5,
    document_id: str | None = None,
    history: list[dict] | None = None,
) -> dict:

    result = agent_graph.invoke(
        {
            "query": query,
            "document_ids": (
                [document_id]
                if document_id is not None
                else []
            ),
            "top_k": top_k,
            "history": history or [],
            "requested_intent": "qa",
        }
    )

    return {
        "query": result["query"],
        "retrieval_query": result["retrieval_query"],
        "answer": result["answer"],
        "sources": result["sources"],
    }


def run_agent(
    query: str,
    document_ids: list[str],
    intent: AgentIntent | None = None,
    top_k: int = 5,
    history: list[dict] | None = None,
) -> dict:

    state = {
        "query": query,
        "document_ids": document_ids,
        "top_k": top_k,
        "history": history or [],
        "retry_count": 0,
    }

    if intent is not None:
        state["requested_intent"] = intent

    result = agent_graph.invoke(state)

    return {
        "query": result["query"],
        "intent": result["intent"],
        "answer": result["answer"],
        "sources": result.get("sources", []),
        "retrieval_query": result.get("retrieval_query"),
        "extracted_data": result.get("extracted_data"),
        "validation_passed": result["validation_passed"],
        "validation_error": result.get("validation_error", ""),
        "retry_count": result.get("retry_count", 0),
    }