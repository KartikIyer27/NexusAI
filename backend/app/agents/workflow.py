from backend.app.agents.graph import build_graph
from backend.app.agents.qa_agent import qa_agent
from backend.app.agents.state import AgentState
from backend.app.agents.summary_agent import summary_agent
from backend.app.agents.comparison_agent import comparison_agent
from backend.app.agents.extraction_agent import extraction_agent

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