import re

from backend.app.agents.state import AgentState, AgentIntent


VALID_INTENTS = {
    "qa",
    "summarization",
    "comparison",
    "extraction",
}


def classify_intent(state: AgentState) -> dict:

    query = state["query"].strip().lower()

    if not query:
        raise ValueError("Query cannot be empty.")

    requested_intent = state.get("requested_intent")

    if requested_intent is not None:

        if requested_intent not in VALID_INTENTS:
            raise ValueError("Unsupported agent intent.")

        return {"intent": requested_intent}

    # Document comparison
    if (
        re.search(r"\b(compare|contrast|differences|similarities)\b", query)
        and re.search(r"\b(documents?|books?|files?|pdfs?|reports?)\b", query)
    ):
        return {"intent": "comparison"}

    # Structured information extraction
    if re.match(
        r"^(please\s+)?extract\b",
        query,
    ):
        return {"intent": "extraction"}

    # Document summarization
    if (
        re.search(r"\b(summarize|summarise|summary|overview)\b", query)
        and re.search(r"\b(document|book|file|pdf|report)\b", query)
    ):
        return {"intent": "summarization"}

    # Default: Document question answering
    return {"intent": "qa"}


def route_intent(state: AgentState) -> AgentIntent:

    return state["intent"]