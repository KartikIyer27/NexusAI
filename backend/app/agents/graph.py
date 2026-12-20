from collections.abc import Callable

from langgraph.graph import StateGraph, START, END

from backend.app.agents.state import AgentState

from backend.app.agents.router import (
    classify_intent,
    route_intent,
)

from backend.app.agents.validator import (
    validate_answer,
    route_after_validation,
    prepare_retry,
    finalize_answer,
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
        raise ValueError(
            f"Missing agent handlers: {missing}"
        )

    workflow = StateGraph(AgentState)

    workflow.add_node(
        "classify_intent",
        classify_intent,
    )

    workflow.add_node(
        "validate",
        validate_answer,
    )

    workflow.add_node(
        "prepare_retry",
        prepare_retry,
    )

    workflow.add_node(
        "finalize",
        finalize_answer,
    )

    for name in required_handlers:

        workflow.add_node(
            name,
            handlers[name],
        )

        workflow.add_edge(
            name,
            "validate",
        )

    workflow.add_edge(
        START,
        "classify_intent",
    )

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

    workflow.add_conditional_edges(
        "validate",
        route_after_validation,
        {
            "retry": "prepare_retry",
            "finish": "finalize",
        },
    )

    workflow.add_edge(
        "prepare_retry",
        "qa",
    )

    workflow.add_edge(
        "finalize",
        END,
    )

    return workflow.compile()