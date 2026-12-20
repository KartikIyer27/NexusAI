import json

import streamlit as st

from api_client import (
    APIError,
    list_documents,
    upload_document,
    delete_document,
    get_suggestions,
    generate_suggestions,
    get_conversation,
    clear_conversation,
    execute_agent,
)


# --------------------------------------------------
# Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="NEXUS AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)


# --------------------------------------------------
# Session state
# --------------------------------------------------

defaults = {
    "suggestion_records": {},
    "selected_document": None,
    "queued_question": None,
    "upload_key": 0,
    "comparison_history": {},
    "extraction_results": {},
    "agent_mode": "Auto",
}

for key, value in defaults.items():

    if key not in st.session_state:
        st.session_state[key] = value


MODE_MAP = {
    "Auto": None,
    "Ask Questions": "qa",
    "Summarize": "summarization",
    "Compare Documents": "comparison",
    "Extract Information": "extraction",
}

MODE_DESCRIPTIONS = {
    "Auto": "Automatically identify the appropriate agent.",
    "Ask Questions": "Chat with your selected document.",
    "Summarize": "Generate a grounded document summary.",
    "Compare Documents": "Identify similarities and differences.",
    "Extract Information": "Extract and export structured information.",
}

INTENT_LABELS = {
    "qa": "Question Answering",
    "summarization": "Summarization",
    "comparison": "Document Comparison",
    "extraction": "Information Extraction",
}


# --------------------------------------------------
# Document upload
# --------------------------------------------------

with st.sidebar:

    st.title("🧠 NEXUS AI")

    st.header("Documents")

    uploaded_file = st.file_uploader(
        "Upload a document",
        type=["pdf", "txt", "md"],
        key=f"upload_{st.session_state.upload_key}",
        help="Maximum file size: 10 MB",
    )

    if st.button(
        "Upload document",
        type="primary",
        use_container_width=True,
        disabled=uploaded_file is None,
    ):

        if uploaded_file.size > 10 * 1024 * 1024:

            st.error("File exceeds the 10 MB limit.")

        else:

            try:

                with st.spinner("Processing document..."):

                    result = upload_document(uploaded_file)

                st.session_state.selected_document = (
                    result["document_id"]
                )

                st.session_state.upload_key += 1

                st.toast("Document uploaded successfully.")

                st.rerun()

            except APIError as exc:

                st.error(str(exc))

    if st.button(
        "Refresh documents",
        use_container_width=True,
    ):
        st.rerun()

    st.divider()


# --------------------------------------------------
# Load documents
# --------------------------------------------------

try:

    documents = list_documents()

except APIError as exc:

    st.error(str(exc))

    st.code(
        "uvicorn backend.app.main:app --reload",
        language="powershell",
    )

    st.stop()


document_map = {
    document["document_id"]: document
    for document in documents
}


# --------------------------------------------------
# Empty state
# --------------------------------------------------

if not documents:

    st.title("Welcome to NEXUS AI")

    st.write(
        "Upload documents to ask questions, generate summaries, "
        "compare information and extract structured data."
    )

    st.info(
        "Upload a PDF, TXT or Markdown document "
        "using the sidebar to get started."
    )

    st.stop()


def document_label(document_id):

    document = document_map.get(document_id)

    if document is None:
        return document_id

    return (
        f"{document['filename']} "
        f"({document_id[:8]})"
    )


# --------------------------------------------------
# Sidebar: document and agent selection
# --------------------------------------------------

if st.session_state.selected_document not in document_map:

    st.session_state.selected_document = (
        documents[0]["document_id"]
    )


with st.sidebar:

    selected_document = st.selectbox(
        "Select document",
        options=list(document_map.keys()),
        format_func=document_label,
        key="selected_document",
    )

    selected_metadata = document_map[selected_document]

    st.caption(
        f"File type: {selected_metadata['file_type'].upper()}"
    )

    st.caption(
        f"Size: {selected_metadata['size_bytes'] / 1024:.1f} KB"
    )

    st.divider()

    st.header("AI Workspace")

    mode = st.radio(
        "Select agent mode",
        options=list(MODE_MAP.keys()),
        key="agent_mode",
    )

    st.caption(MODE_DESCRIPTIONS[mode])

    is_comparison = mode == "Compare Documents"

    if is_comparison:

        comparison_key = (
            f"compare_selection_{selected_document}"
        )

        if comparison_key in st.session_state:

            st.session_state[comparison_key] = [
                document_id
                for document_id in st.session_state[comparison_key]
                if document_id in document_map
            ]

        active_document_ids = st.multiselect(
            "Documents to compare",
            options=list(document_map.keys()),
            default=[selected_document],
            format_func=document_label,
            max_selections=5,
            key=comparison_key,
        )

        comparison_history_key = tuple(
            sorted(active_document_ids)
        )

        st.caption("Select between 2 and 5 documents.")

    else:

        active_document_ids = [selected_document]
        comparison_history_key = None

    st.divider()

    if is_comparison:

        if st.button(
            "Clear comparison history",
            use_container_width=True,
        ):

            st.session_state.comparison_history.pop(
                comparison_history_key,
                None,
            )

            st.rerun()

    else:

        if st.button(
            "Clear conversation",
            use_container_width=True,
        ):

            try:

                clear_conversation(selected_document)

                st.session_state.extraction_results.pop(
                    selected_document,
                    None,
                )

                st.toast("Conversation cleared.")

                st.rerun()

            except APIError as exc:

                st.error(str(exc))

    with st.expander("Delete selected document"):

        confirm_delete = st.checkbox(
            "Confirm deletion",
            key=f"delete_confirm_{selected_document}",
        )

        if st.button(
            "Delete permanently",
            disabled=not confirm_delete,
            key=f"delete_{selected_document}",
            use_container_width=True,
        ):

            try:

                delete_document(selected_document)

                st.session_state.suggestion_records.pop(
                    selected_document,
                    None,
                )

                st.session_state.extraction_results.pop(
                    selected_document,
                    None,
                )

                for key in list(
                    st.session_state.comparison_history.keys()
                ):

                    if selected_document in key:

                        del st.session_state.comparison_history[key]

                st.toast("Document deleted.")

                st.rerun()

            except APIError as exc:

                st.error(str(exc))


# --------------------------------------------------
# Main page
# --------------------------------------------------

st.title("NEXUS AI")

if is_comparison:

    st.subheader("Multi-document comparison")

    st.caption(
        "Comparison history is stored for the current session."
    )

    if len(active_document_ids) < 2:

        st.info(
            "Select at least two documents from the sidebar."
        )

        st.stop()

    for document_id in active_document_ids:

        st.write(f"• {document_map[document_id]['filename']}")

else:

    st.subheader(selected_metadata["filename"])

st.caption(MODE_DESCRIPTIONS[mode])

st.divider()


# --------------------------------------------------
# Suggested questions
# --------------------------------------------------

@st.fragment(run_every="3s")
def display_suggestions(document_id):

    st.markdown("### Suggested questions")

    records = st.session_state.suggestion_records

    record = records.get(document_id)

    should_fetch = (
        document_id not in records
        or (
            record is not None
            and record["status"] in {
                "pending",
                "processing",
            }
        )
    )

    try:

        if should_fetch:

            record = get_suggestions(document_id)

            records[document_id] = record

        if record is None:

            st.info("Suggestions are not available yet.")

            if st.button(
                "Generate suggested questions",
                key=f"generate_{document_id}",
            ):

                records[document_id] = (
                    generate_suggestions(document_id)
                )

                st.rerun()

            return

        status = record["status"]

        if status in {"pending", "processing"}:

            st.info("Generating suggested questions...")

        elif status == "failed":

            st.warning(
                record.get("error")
                or "Question generation failed."
            )

            if st.button(
                "Retry generation",
                key=f"retry_{document_id}",
            ):

                records[document_id] = (
                    generate_suggestions(document_id)
                )

                st.rerun()

        elif status == "completed":

            for index, question in enumerate(
                record["questions"]
            ):

                if st.button(
                    question,
                    key=f"suggestion_{document_id}_{index}",
                    use_container_width=True,
                ):

                    st.session_state.queued_question = (
                        document_id,
                        question,
                    )

                    st.rerun()

    except APIError as exc:

        st.error(str(exc))


if mode in {"Auto", "Ask Questions"}:

    display_suggestions(selected_document)

    st.divider()


# --------------------------------------------------
# Display source references
# --------------------------------------------------

def display_sources(sources):

    if not sources:
        return

    with st.expander(f"Sources ({len(sources)})"):

        for source in sources:

            source_document_id = source.get(
                "document_id", ""
            )

            metadata = document_map.get(
                source_document_id, {}
            )

            filename = metadata.get(
                "filename",
                source_document_id,
            )

            st.markdown(
                f"**[{source['source']}] — "
                f"Chunk {source['chunk_index']}**"
            )

            st.caption(f"Document: {filename}")

            score_fields = {
                "similarity_score": "Semantic",
                "bm25_score": "BM25",
                "rrf_score": "RRF",
                "reranker_score": "Reranker",
            }

            scores = []

            for key, label in score_fields.items():

                value = source.get(key)

                if value is not None:

                    scores.append(
                        f"{label}: {value:.4f}"
                    )

            if scores:

                st.caption(" | ".join(scores))

            st.text(
                source.get(
                    "text",
                    "Source passage unavailable.",
                )
            )

            st.divider()


# --------------------------------------------------
# Load conversation history
# --------------------------------------------------

if is_comparison:

    history = st.session_state.comparison_history.setdefault(
        comparison_history_key,
        [],
    )

else:

    try:

        history = get_conversation(selected_document)

    except APIError as exc:

        st.error(str(exc))
        st.stop()


for message in history:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message["role"] == "assistant":

            if message.get("intent"):

                st.caption(
                    "Agent: "
                    + INTENT_LABELS.get(
                        message["intent"],
                        message["intent"],
                    )
                )

            display_sources(
                message.get("sources", [])
            )


# --------------------------------------------------
# Mode-specific quick actions
# --------------------------------------------------

quick_question = None

if mode == "Summarize":

    if st.button(
        "Generate document summary",
        type="primary",
    ):

        quick_question = (
            "Summarize this document and highlight "
            "its main concepts and key takeaways."
        )

elif mode == "Compare Documents":

    if st.button(
        "Compare selected documents",
        type="primary",
    ):

        quick_question = (
            "Compare these documents and highlight "
            "their main similarities and differences."
        )

elif mode == "Extract Information":

    if st.button(
        "Extract key information",
        type="primary",
    ):

        quick_question = (
            "Extract the most important information "
            "and key facts from this document."
        )


# --------------------------------------------------
# Question input
# --------------------------------------------------

placeholders = {
    "Auto": "Ask a question or request a summary or extraction...",
    "Ask Questions": "Ask anything about this document...",
    "Summarize": "Specify what you want summarized...",
    "Compare Documents": "What would you like to compare?",
    "Extract Information": "Specify the fields you want extracted...",
}


custom_question = st.chat_input(
    placeholders[mode]
)

queued = st.session_state.queued_question

st.session_state.queued_question = None

suggested_question = None

if (
    queued
    and queued[0] == selected_document
    and mode in {"Auto", "Ask Questions"}
):

    suggested_question = queued[1]


question = (
    custom_question
    or suggested_question
    or quick_question
)


# --------------------------------------------------
# Execute selected agent
# --------------------------------------------------

if question and question.strip():

    requested_intent = MODE_MAP[mode]

    if suggested_question and not custom_question:

        requested_intent = "qa"

    with st.chat_message("user"):

        st.markdown(question)

    with st.chat_message("assistant"):

        try:

            with st.spinner(
                "Analyzing documents and generating response..."
            ):

                result = execute_agent(
                    query=question,
                    document_ids=active_document_ids,
                    intent=requested_intent,
                    top_k=5,
                    persist_history=not is_comparison,
                )

            answer = result["answer"]

            sources = result.get("sources", [])

            actual_intent = result.get("intent")

            st.caption(
                f"Agent: "
                f"{INTENT_LABELS.get(actual_intent, actual_intent)}"
            )

            if result.get("validation_passed") is False:

                st.warning(answer)

            else:

                st.markdown(answer)

                display_sources(sources)

                if result.get("retry_count", 0) > 0:

                    st.caption(
                        "Retrieval refined automatically."
                    )

                if is_comparison:

                    history.extend([
                        {
                            "role": "user",
                            "content": question,
                        },
                        {
                            "role": "assistant",
                            "content": answer,
                            "sources": sources,
                            "intent": actual_intent,
                        },
                    ])

                extracted_data = result.get(
                    "extracted_data"
                )

                if (
                    actual_intent == "extraction"
                    and extracted_data
                    and not is_comparison
                ):

                    st.session_state.extraction_results[
                        selected_document
                    ] = extracted_data

        except APIError as exc:

            st.error(str(exc))


# --------------------------------------------------
# Structured JSON output and export
# --------------------------------------------------

if not is_comparison:

    extracted_data = (
        st.session_state.extraction_results.get(
            selected_document
        )
    )

    if extracted_data and mode in {
        "Auto",
        "Extract Information",
    }:

        with st.expander(
            "Latest structured extraction",
            expanded=True,
        ):

            st.json(extracted_data)

            st.download_button(
                label="Download JSON",
                data=json.dumps(
                    extracted_data,
                    indent=4,
                    ensure_ascii=False,
                ),
                file_name="nexus_extraction.json",
                mime="application/json",
                use_container_width=True,
            )