from collections.abc import Callable

from langgraph.graph import StateGraph, START, END

from backend.app.agents.state import AgentState
from backend.app.agents.router import (
    classify_intent,
    route_intent,
)


def build_graph(
    handlers: dict[str, Callable],
):

    required_handlers = {
        "qa",
        "summarization",
        "comparison",
        "extraction",
    }

    missing = required_handlers - handlers.keys()

    if missing:
        raise ValueError(f"Missing agent handlers: {missing}")

    workflow = StateGraph(AgentState)

    workflow.add_node("classify_intent", classify_intent)

    for name in required_handlers:

        workflow.add_node(name, handlers[name])

        workflow.add_edge(name, END)

    workflow.add_edge(START, "classify_intent")

    workflow.add_conditional_edges(
        "classify_intent",
        route_intent,
        {
            "qa": "qa",
            "summarization": "summarization",
            "comparison": "comparison",
            "extraction": "extraction",
        },
    )

    return workflow.compile()