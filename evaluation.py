
import time
import pandas as pd

from naive_rag import ask_naive
from advanced_rag import ask_advanced


# ==========================================
# 1. EVALUATION QUESTIONS
# ==========================================

TEST_QUESTIONS = [

    {
        "question": "How is climate vulnerability related to economic growth?",
        "relevant_sources": ["paper1_climate_vulnerability.pdf"]
    },

    {
        "question": "What role does adaptive capacity play in climate vulnerability?",
        "relevant_sources": ["paper1_climate_vulnerability.pdf"]
    },

    {
        "question": "How can climate vulnerability affect developing economies?",
        "relevant_sources": ["paper1_climate_vulnerability.pdf"]
    },

    {
        "question": "What is the relationship between climate change and economic development?",
        "relevant_sources": ["paper2_climate_development.pdf"]
    },

    {
        "question": "What development challenges are associated with climate change?",
        "relevant_sources": ["paper2_climate_development.pdf"]
    },

    {
        "question": "How can development planning respond to climate risks?",
        "relevant_sources": ["paper2_climate_development.pdf"]
    },

    {
        "question": "What is carbon pricing?",
        "relevant_sources": ["paper3_carbon_pricing_2026.pdf"]
    },

    {
        "question": "What are the main types of carbon pricing instruments?",
        "relevant_sources": ["paper3_carbon_pricing_2026.pdf"]
    },

    {
        "question": "How do emissions trading systems work?",
        "relevant_sources": ["paper3_carbon_pricing_2026.pdf"]
    },

    {
        "question": "How do carbon taxes aim to reduce emissions?",
        "relevant_sources": ["paper3_carbon_pricing_2026.pdf"]
    },

    {
        "question": "What is the role of climate finance in climate action?",
        "relevant_sources": [
            "paper1_climate_vulnerability.pdf",
            "paper2_climate_development.pdf"
        ]
    },

    {
        "question": "How are climate adaptation and development connected?",
        "relevant_sources": ["paper2_climate_development.pdf"]
    },

    {
        "question": "What is the difference between climate vulnerability and adaptive capacity?",
        "relevant_sources": ["paper1_climate_vulnerability.pdf"]
    },

    {
        "question": "What policy instruments can support carbon mitigation?",
        "relevant_sources": ["paper3_carbon_pricing_2026.pdf"]
    },

    {
        "question": "What are the potential economic effects of carbon pricing?",
        "relevant_sources": ["paper3_carbon_pricing_2026.pdf"]
    },

    {
        "question": "How can countries finance climate-resilient development?",
        "relevant_sources": ["paper2_climate_development.pdf"]
    },

    {
        "question": "Why is climate resilience important for developing countries?",
        "relevant_sources": [
            "paper1_climate_vulnerability.pdf",
            "paper2_climate_development.pdf"
        ]
    },

    {
        "question": "What trends are reported in global carbon pricing?",
        "relevant_sources": ["paper3_carbon_pricing_2026.pdf"]
    },

    {
        "question": "How can climate risks influence long-term economic outcomes?",
        "relevant_sources": [
            "paper1_climate_vulnerability.pdf",
            "paper2_climate_development.pdf"
        ]
    },

    {
        "question": "What are the key considerations when designing carbon pricing policies?",
        "relevant_sources": ["paper3_carbon_pricing_2026.pdf"]
    }

]


# ==========================================
# 2. PRECISION@5, RECALL@5 AND MRR
# ==========================================

def calculate_metrics(
    retrieved_documents,
    relevant_sources,
    k=5
):

    relevant_sources = set(relevant_sources)

    retrieved_sources = [

        item.get("payload", {}).get("source", "")

        for item in retrieved_documents[:k]

    ]

    # Precision@5

    relevant_hits = [

        source

        for source in retrieved_sources

        if source in relevant_sources

    ]

    precision = len(relevant_hits) / k

    # Recall@5

    recall = (

        len(set(relevant_hits)) / len(relevant_sources)

        if relevant_sources

        else 0

    )

    # Mean Reciprocal Rank (MRR)

    reciprocal_rank = 0

    for rank, source in enumerate(
        retrieved_sources,
        start=1
    ):

        if source in relevant_sources:

            reciprocal_rank = 1 / rank

            break

    return precision, recall, reciprocal_rank


# ==========================================
# 3. RUN EVALUATION
# ==========================================

def run_evaluation(progress_callback=None):

    results = []

    total_questions = len(TEST_QUESTIONS) * 2

    completed = 0

    approaches = [

        ("Naive RAG", ask_naive),

        ("Advanced RAG", ask_advanced)

    ]

    for approach_name, rag_function in approaches:

        for item in TEST_QUESTIONS:

            question = item["question"]

            relevant_sources = item["relevant_sources"]

            # Measure response time

            start_time = time.perf_counter()

            result = rag_function(question)

            end_time = time.perf_counter()

            response_time = end_time - start_time

            # Calculate retrieval metrics

            precision, recall, mrr = calculate_metrics(

                result["retrieved"],

                relevant_sources,

                k=5

            )

            # Save individual results

            results.append({

                "Approach": approach_name,

                "Question": question,

                "Precision@5": precision,

                "Recall@5": recall,

                "MRR": mrr,

                "Response Time (seconds)": response_time

            })

            completed += 1

            if progress_callback:

                progress_callback(
                    completed / total_questions
                )

    # ======================================
    # 4. CREATE DETAILED RESULTS
    # ======================================

    detailed_results = pd.DataFrame(results)

    # ======================================
    # 5. CALCULATE AVERAGE PERFORMANCE
    # ======================================

    summary_results = (

        detailed_results

        .groupby("Approach")

        [[

            "Precision@5",

            "Recall@5",

            "MRR",

            "Response Time (seconds)"

        ]]

        .mean()

        .reset_index()

    )

    return summary_results, detailed_results
