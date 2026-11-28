
import streamlit as st

from naive_rag import ask_naive
from advanced_rag import ask_advanced
from evaluation import run_evaluation


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Climate Multi-Document RAG",
    page_icon="🌍",
    layout="wide"
)


# ==========================================
# 2. APPLICATION HEADER
# ==========================================

st.title("🌍 Climate Multi-Document RAG Chatbot")

st.write(
    "Compare Naive RAG and Advanced RAG "
    "using three climate research documents."
)

st.divider()


# ==========================================
# 3. SIDEBAR
# ==========================================

st.sidebar.title("RAG Configuration")

approach = st.sidebar.selectbox(
    "Select RAG Architecture",
    ["Naive RAG", "Advanced RAG"]
)

st.sidebar.divider()

st.sidebar.subheader("Document Collection")

st.sidebar.write("Collection: climate_multi_document")
st.sidebar.write("Indexed chunks: 574")
st.sidebar.write("Documents: 3 PDF files")


# ==========================================
# 4. CREATE TWO TABS
# ==========================================

chat_tab, evaluation_tab = st.tabs(
    ["💬 Chatbot", "📊 Evaluation Dashboard"]
)


# ==========================================
# 5. CHATBOT TAB
# ==========================================

with chat_tab:

    st.subheader("Ask a Research Question")

    if approach == "Naive RAG":

        st.info(
            "Naive RAG: Semantic retrieval followed "
            "by answer generation."
        )

    else:

        st.info(
            "Advanced RAG: Query rewriting, semantic "
            "retrieval, BM25, rank fusion and reranking."
        )

    question = st.text_area(
        "Enter your research question:",
        placeholder=(
            "Example: What is the relationship between "
            "climate vulnerability and economic growth?"
        ),
        height=120
    )

    if st.button("Generate Answer", type="primary"):

        if not question.strip():

            st.warning("Please enter a question.")

        else:

            try:

                with st.spinner("Processing your question..."):

                    if approach == "Naive RAG":

                        result = ask_naive(question.strip())

                    else:

                        result = ask_advanced(question.strip())


                st.subheader("Generated Answer")

                st.write(result["answer"])


                # Display rewritten query

                if result.get("rewritten_query"):

                    st.subheader("Rewritten Search Query")

                    st.info(result["rewritten_query"])


                # Display sources

                st.subheader("Retrieved Sources")

                for source in result["sources"]:

                    st.write(
                        f"- {source['source']} "
                        f"| Page: {source['page']}"
                    )


                # Display retrieved chunks

                with st.expander("View Retrieved Document Chunks"):

                    for index, item in enumerate(
                        result["retrieved"],
                        start=1
                    ):

                        payload = item.get("payload", {})

                        st.markdown(f"**Chunk {index}**")

                        st.write(
                            f"Document: {payload.get('source')}"
                        )

                        st.write(
                            f"Page: {payload.get('page')}"
                        )

                        st.write(payload.get("text", ""))

                        st.divider()


            except Exception as error:

                st.error(f"Chatbot error: {error}")


# ==========================================
# 6. EVALUATION DASHBOARD
# ==========================================

with evaluation_tab:

    st.subheader("RAG Performance Evaluation")

    st.write(
        "This module evaluates both RAG approaches "
        "using the same 20 research questions."
    )

    st.markdown(
        """
        **Evaluation metrics**

        - Precision@5
        - Recall@5
        - Mean Reciprocal Rank (MRR)
        - Average Response Time
        """
    )

    st.warning(
        "The relevance labels are preliminary document-level "
        "labels. Verify them against the PDFs before using "
        "the results in an academic report."
    )

    if st.button("Run Evaluation", type="primary"):

        try:

            progress_bar = st.progress(0)

            status = st.empty()

            def update_progress(value):

                progress_bar.progress(value)

                status.write(
                    f"Evaluation progress: {value * 100:.0f}%"
                )

            with st.spinner(
                "Evaluating Naive RAG and Advanced RAG..."
            ):

                summary, detailed_results = run_evaluation(
                    progress_callback=update_progress
                )


            status.success("Evaluation completed successfully!")


            # ==================================
            # SUMMARY TABLE
            # ==================================

            st.subheader("Average Performance Comparison")

            st.dataframe(
                summary.style.format({
                    "Precision@5": "{:.3f}",
                    "Recall@5": "{:.3f}",
                    "MRR": "{:.3f}",
                    "Response Time (seconds)": "{:.2f}"
                }),
                use_container_width=True
            )


            # ==================================
            # PERFORMANCE CHARTS
            # ==================================

            st.subheader("Performance Comparison")

            chart_data = summary.set_index("Approach")

            metric_columns = [
                "Precision@5",
                "Recall@5",
                "MRR"
            ]

            st.bar_chart(
                chart_data[metric_columns]
            )

            st.subheader("Response Time Comparison")

            st.bar_chart(
                chart_data[["Response Time (seconds)"]]
            )


            # ==================================
            # DETAILED RESULTS
            # ==================================

            st.subheader("Question-Level Results")

            st.dataframe(
                detailed_results,
                use_container_width=True
            )


            # ==================================
            # DOWNLOAD RESULTS
            # ==================================

            csv_data = detailed_results.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                label="Download Evaluation Results",
                data=csv_data,
                file_name="rag_evaluation_results.csv",
                mime="text/csv"
            )


            st.caption(
                "Precision, Recall and MRR measure retrieval "
                "against the supplied relevance labels. They "
                "do not independently measure answer correctness."
            )


        except Exception as error:

            st.error(
                f"Evaluation error: {error}"
            )


# ==========================================
# 7. FOOTER
# ==========================================

st.divider()

st.caption(
    "Climate Multi-Document RAG | "
    "Naive RAG vs Advanced RAG"
)
