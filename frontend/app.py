import streamlit as st

from api_client import (
    APIError,
    list_documents,
    upload_document,
    delete_document,
    get_suggestions,
    generate_suggestions,
    ask_question,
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
    "chat_histories": {},
    "suggestion_records": {},
    "selected_document": None,
    "queued_question": None,
    "upload_key": 0,
}

for key, value in defaults.items():

    if key not in st.session_state:
        st.session_state[key] = value


# --------------------------------------------------
# Sidebar: document upload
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

                    result = upload_document(
                        uploaded_file
                    )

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
        "Upload a document to explore its content, "
        "discover suggested questions and receive "
        "answers with source references."
    )

    st.info(
        "Upload a PDF, TXT or Markdown document "
        "using the sidebar to get started."
    )

    st.stop()


# --------------------------------------------------
# Sidebar: document selection
# --------------------------------------------------

if (
    st.session_state.selected_document
    not in document_map
):

    st.session_state.selected_document = (
        documents[0]["document_id"]
    )


with st.sidebar:

    selected_document = st.selectbox(
        "Select document",
        options=list(document_map.keys()),
        format_func=lambda document_id: (
            f"{document_map[document_id]['filename']} "
            f"({document_id[:8]})"
        ),
        key="selected_document",
    )

    selected_metadata = document_map[
        selected_document
    ]

    st.caption(
        f"File type: "
        f"{selected_metadata['file_type'].upper()}"
    )

    st.caption(
        f"Size: "
        f"{selected_metadata['size_bytes'] / 1024:.1f} KB"
    )

    st.divider()

    if st.button(
        "Clear conversation",
        use_container_width=True,
    ):

        st.session_state.chat_histories[
            selected_document
        ] = []

        st.rerun()

    with st.expander("Delete document"):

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

                st.session_state.chat_histories.pop(
                    selected_document,
                    None,
                )

                st.session_state.suggestion_records.pop(
                    selected_document,
                    None,
                )

                st.toast("Document deleted.")

                st.rerun()

            except APIError as exc:

                st.error(str(exc))


# --------------------------------------------------
# Main page
# --------------------------------------------------

st.title("NEXUS AI")

st.subheader(
    selected_metadata["filename"]
)

st.caption(
    "Ask questions and receive document-grounded "
    "answers with source references."
)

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

            record = get_suggestions(
                document_id
            )

            records[document_id] = record

        if record is None:

            st.info(
                "Suggestions are not available yet."
            )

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

            st.info(
                "Generating suggested questions..."
            )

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


display_suggestions(selected_document)

st.divider()


# --------------------------------------------------
# Conversation history
# --------------------------------------------------

history = st.session_state.chat_histories.setdefault(
    selected_document,
    [],
)


def display_sources(sources):

    if not sources:
        return

    with st.expander(
        f"Sources ({len(sources)})"
    ):

        for source in sources:

            st.markdown(
                f"**[{source['source']}] — "
                f"Chunk {source['chunk_index']}**"
            )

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


for message in history:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message["role"] == "assistant":

            display_sources(
                message.get("sources", [])
            )


# --------------------------------------------------
# Custom or suggested question
# --------------------------------------------------

custom_question = st.chat_input(
    "Ask anything about this document..."
)

queued = st.session_state.queued_question

st.session_state.queued_question = None

suggested_question = None

if queued and queued[0] == selected_document:

    suggested_question = queued[1]

question = (
    custom_question
    or suggested_question
)


# --------------------------------------------------
# Generate answer
# --------------------------------------------------

if question and question.strip():

    history.append({
        "role": "user",
        "content": question,
    })

    with st.chat_message("user"):

        st.markdown(question)

    with st.chat_message("assistant"):

        try:

            with st.spinner(
                "Searching document and generating answer..."
            ):

                result = ask_question(
                    document_id=selected_document,
                    query=question,
                    top_k=5,
                    history=[
                        {
                            "role": message["role"],
                            "content": message["content"][:4000],
                        }
                        for message in history[:-1][-6:]
                    ],
                )

            answer = result["answer"]

            sources = result.get(
                "sources",
                [],
            )

            st.markdown(answer)

            display_sources(sources)

            history.append({
                "role": "assistant",
                "content": answer,
                "sources": sources,
            })

        except APIError as exc:

            st.error(str(exc))