import re

from backend.app.agents.state import AgentState


NO_RESULTS_ANSWER = (
    "I could not find relevant information "
    "in the uploaded documents."
)


def validate_answer(state: AgentState) -> dict:

    answer = state.get("answer", "").strip()
    sources = state.get("sources", [])

    def fail(reason: str) -> dict:

        return {
            "validation_passed": False,
            "validation_error": reason,
        }

    if not answer:
        return fail("Answer is empty.")

    # Valid RAG response when retrieval finds nothing.
    if not sources and answer == NO_RESULTS_ANSWER:

        return {
            "validation_passed": True,
            "validation_error": "",
        }

    if not sources:
        return fail("No sources provided.")

    labels = [
        source.get("source")
        for source in sources
    ]

    if any(not label for label in labels):
        return fail("Source label is missing.")

    valid_labels = set(labels)

    if len(valid_labels) != len(labels):
        return fail("Duplicate source labels.")

    document_ids = state.get("document_ids", [])

    if document_ids:

        if any(
            source.get("document_id") not in document_ids
            for source in sources
        ):
            return fail("Source document scope mismatch.")

    citation_blocks = re.findall(
        r"\[([^\[\]]+)\]",
        answer,
    )

    cited_labels = set()

    for block in citation_blocks:

        cited_labels.update(
            re.findall(r"\bS\d+\b", block)
        )

    if cited_labels - valid_labels:

        return fail("Answer contains invalid citations.")

    # Valid extraction response when all fields are missing.
    if state.get("intent") == "extraction":

        fields = state.get(
            "extracted_data", {}
        ).get("fields", [])

        if fields and all(
            field["value"] is None
            for field in fields
        ):

            return {
                "validation_passed": True,
                "validation_error": "",
            }

    if not cited_labels:
        return fail("Answer does not contain citations.")

    return {
        "validation_passed": True,
        "validation_error": "",
    }


def route_after_validation(state: AgentState) -> str:

    if state.get("validation_passed"):
        return "finish"

    if (
        state.get("intent") == "qa"
        and state.get("retry_count", 0) < 1
    ):
        return "retry"

    return "finish"


def prepare_retry(state: AgentState) -> dict:

    return {
        "retry_count": state.get("retry_count", 0) + 1,
        "top_k": min(
            state.get("top_k", 5) + 5,
            20,
        ),
    }


def finalize_answer(state: AgentState) -> dict:

    if state.get("validation_passed"):
        return {}

    return {
        "answer": (
            "I could not produce an answer with valid "
            "source references. Please try rephrasing "
            "your request."
        ),
        "sources": [],
        "extracted_data": {},
    }