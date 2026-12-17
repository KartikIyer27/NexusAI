import streamlit as st
import requests
import plotly.express as px
import pandas as pd


# --------------------------------------------------
# Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="NEXUS AI | Evaluation Dashboard",
    page_icon="🧠",
    layout="wide",
)


# --------------------------------------------------
# Backend configuration
# --------------------------------------------------

API_BASE_URL = "http://127.0.0.1:8000"


# --------------------------------------------------
# Page header
# --------------------------------------------------

st.title("🧠 NEXUS AI")
st.subheader("Retrieval Evaluation Dashboard")

st.markdown(
    """
    Compare different retrieval strategies used in NEXUS AI.

    Evaluate semantic retrieval, hybrid retrieval, and reranking
    using your verified evaluation datasets.
    """
)

st.divider()


# --------------------------------------------------
# Sidebar
# --------------------------------------------------

st.sidebar.title("Configuration")

dataset_id = st.sidebar.text_input(
    "Evaluation Dataset ID",
    placeholder="Enter your dataset ID",
)

top_k = st.sidebar.selectbox(
    "Top K",
    options=[3, 5, 10, 15],
    index=1,
)

compare_button = st.sidebar.button(
    "Compare Retrieval Methods",
    type="primary",
    use_container_width=True,
)


# --------------------------------------------------
# Backend API connection
# --------------------------------------------------

def fetch_comparison(dataset_id: str, top_k: int):

    url = (
        f"{API_BASE_URL}/evaluation/datasets/"
        f"{dataset_id}/compare"
    )

    response = requests.get(
        url,
        params={"top_k": top_k},
        timeout=30,
    )

    response.raise_for_status()

    return response.json()


# --------------------------------------------------
# Dashboard content
# --------------------------------------------------

if compare_button:

    if not dataset_id.strip():

        st.warning("Please enter an evaluation dataset ID.")

    else:

        try:

            with st.spinner("Fetching evaluation results..."):

                result = fetch_comparison(
                    dataset_id=dataset_id.strip(),
                    top_k=top_k,
                )

            st.session_state["comparison_result"] = result

            st.success("Evaluation results loaded successfully!")

        except requests.exceptions.ConnectionError:

            st.error(
                "Cannot connect to the FastAPI backend. "
                "Please make sure the backend server is running."
            )

        except requests.exceptions.HTTPError as exc:

            st.error(
                f"API returned an error: {exc.response.text}"
            )

        except requests.exceptions.RequestException as exc:

            st.error(f"Request failed: {exc}")


# --------------------------------------------------
# Display comparison results
# --------------------------------------------------

if "comparison_result" in st.session_state:

    result = st.session_state["comparison_result"]

    st.header("Evaluation Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Methods Compared",
        len(result["methods_compared"]),
    )

    col2.metric(
        "Top K",
        result["top_k"],
    )

    col3.metric(
        "Dataset ID",
        result["dataset_id"][:8] + "...",
    )

    st.divider()

    st.header("Retrieval Method Comparison")

    comparison = result["comparison"]

    metric_names = sorted(
        {
            metric
            for method_result in comparison.values()
            for metric in method_result["average_metrics"]
        }
    )

    rows = []

    for method, details in comparison.items():

        row = {
            "Retrieval Method": method,
        }

        row.update(details["average_metrics"])

        rows.append(row)

    st.dataframe(
        rows,
        use_container_width=True,
        hide_index=True,
    )

    st.divider()

    st.header("Best Performing Methods")

        # --------------------------------------------------
    # Interactive metric visualizations
    # --------------------------------------------------

    st.divider()

    st.header("Performance Visualization")

    chart_data = []

    for method, details in comparison.items():

        for metric, score in details["average_metrics"].items():

            chart_data.append({
                "Method": method,
                "Metric": metric,
                "Score": score,
            })

    chart_df = pd.DataFrame(chart_data)

    if not chart_df.empty:

        # Grouped bar chart
        st.subheader("Retrieval Metrics Comparison")

        fig = px.bar(
            chart_df,
            x="Metric",
            y="Score",
            color="Method",
            barmode="group",
            text_auto=".3f",
            title="Performance Across Retrieval Methods",
        )

        fig.update_layout(
            yaxis_title="Score",
            xaxis_title="Evaluation Metric",
            yaxis=dict(range=[0, 1.05]),
            legend_title="Retrieval Method",
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
        )

        # Individual metric comparison
        st.subheader("Select a Metric")

        selected_metric = st.selectbox(
            "Metric",
            options=sorted(chart_df["Metric"].unique()),
        )

        metric_df = chart_df[
            chart_df["Metric"] == selected_metric
        ]

        metric_fig = px.bar(
            metric_df,
            x="Method",
            y="Score",
            color="Method",
            text_auto=".3f",
            title=f"{selected_metric} Comparison",
        )

        metric_fig.update_layout(
            yaxis=dict(range=[0, 1.05]),
            showlegend=False,
        )

        st.plotly_chart(
            metric_fig,
            use_container_width=True,
        )

    else:

        st.warning("No metric data available for visualization.")

    best_methods = result["best_methods"]

    cols = st.columns(len(best_methods))

    for col, (metric, details) in zip(cols, best_methods.items()):

        col.metric(
            label=metric,
            value=f"{details['score']:.4f}",
            help=f"Best method: {details['method']}",
        )

    st.divider()

        # --------------------------------------------------
    # Question-level retrieval analysis
    # --------------------------------------------------

    st.divider()

    st.header("Question-Level Analysis")

    available_methods = list(comparison.keys())

    selected_method = st.selectbox(
        "Select retrieval method",
        options=available_methods,
        key="question_analysis_method",
    )

    question_results = comparison[selected_method].get(
        "question_results", []
    )

    if question_results:

        for index, question in enumerate(question_results, start=1):

            with st.expander(
                f"Question {index}: {question['query']}"
            ):

                st.write(
                    f"**Question ID:** {question['question_id']}"
                )

                st.write(
                    f"**Category:** {question['category']}"
                )

                col1, col2 = st.columns(2)

                col1.write("**Relevant chunks**")
                col1.write(
                    question["relevant_chunk_ids"]
                )

                col2.write("**Retrieved chunks**")
                col2.write(
                    question["retrieved_chunk_ids"]
                )

                st.write("**Retrieval metrics**")

                metric_columns = st.columns(
                    len(question["metrics"])
                )

                for col, (metric, score) in zip(
                    metric_columns,
                    question["metrics"].items(),
                ):

                    col.metric(
                        metric,
                        f"{score:.4f}",
                    )

                retrieved = set(
                    question["retrieved_chunk_ids"]
                )

                relevant = set(
                    question["relevant_chunk_ids"]
                )

                correctly_retrieved = retrieved & relevant
                missed_chunks = relevant - retrieved

                st.write(
                    f"**Correctly retrieved:** "
                    f"{sorted(correctly_retrieved)}"
                )

                st.write(
                    f"**Missed relevant chunks:** "
                    f"{sorted(missed_chunks)}"
                )

    else:

        st.info(
            "No answerable question-level results are available."
        )

        # --------------------------------------------------
    # Side-by-side ranking comparison
    # --------------------------------------------------

    st.divider()

    st.header("Retrieval Ranking Comparison")

    methods = list(comparison.keys())

    if len(methods) >= 2:

        col1, col2 = st.columns(2)

        with col1:
            method_a = st.selectbox(
                "First retrieval method",
                options=methods,
                index=methods.index("hybrid")
                if "hybrid" in methods else 0,
                key="ranking_method_a",
            )

        with col2:
            method_b = st.selectbox(
                "Second retrieval method",
                options=methods,
                index=methods.index("reranked")
                if "reranked" in methods else 1,
                key="ranking_method_b",
            )

        question_ids = {
            item["question_id"]
            for item in comparison[method_a]["question_results"]
        }

        question_ids &= {
            item["question_id"]
            for item in comparison[method_b]["question_results"]
        }

        if question_ids:

            selected_question_id = st.selectbox(
                "Select question",
                options=sorted(question_ids),
                key="ranking_question",
            )

            def get_question(method, question_id):
                return next(
                    item
                    for item in comparison[method]["question_results"]
                    if item["question_id"] == question_id
                )

            result_a = get_question(
                method_a,
                selected_question_id,
            )

            result_b = get_question(
                method_b,
                selected_question_id,
            )

            col1, col2 = st.columns(2)

            for col, method, question_result in [
                (col1, method_a, result_a),
                (col2, method_b, result_b),
            ]:

                with col:

                    st.subheader(method.title())

                    retrieved = question_result[
                        "retrieved_chunk_ids"
                    ]

                    relevant = set(
                        question_result["relevant_chunk_ids"]
                    )

                    for rank, chunk_id in enumerate(
                        retrieved,
                        start=1,
                    ):

                        if chunk_id in relevant:
                            st.success(
                                f"Rank {rank} | Chunk {chunk_id} "
                                f"✓ Relevant"
                            )
                        else:
                            st.write(
                                f"Rank {rank} | Chunk {chunk_id}"
                            )

            relevant_chunks = set(
                result_a["relevant_chunk_ids"]
            )

            rank_a = next(
                (
                    index
                    for index, chunk_id in enumerate(
                        result_a["retrieved_chunk_ids"],
                        start=1,
                    )
                    if chunk_id in relevant_chunks
                ),
                None,
            )

            rank_b = next(
                (
                    index
                    for index, chunk_id in enumerate(
                        result_b["retrieved_chunk_ids"],
                        start=1,
                    )
                    if chunk_id in relevant_chunks
                ),
                None,
            )

            st.subheader("Ranking Improvement")

            col1, col2 = st.columns(2)

            col1.metric(
                f"{method_a.title()} relevant rank",
                rank_a if rank_a is not None else "Not found",
            )

            col2.metric(
                f"{method_b.title()} relevant rank",
                rank_b if rank_b is not None else "Not found",
            )

        else:

            st.info(
                "No common evaluated questions exist "
                "between these two methods."
            )

    else:

        st.info("At least two retrieval methods are required.")

        
    st.header("Evaluation Details")

    with st.expander("View complete API response"):

        st.json(result)

else:

    st.info(
        "Enter an evaluation dataset ID in the sidebar "
        "and click Compare Retrieval Methods to begin."
    )