
# ==========================================
# NAIVE RETRIEVAL AUGMENTED GENERATION (RAG)
# ==========================================

from rag_utils import (
    qdrant_search,
    answer_from_context
)


# ==========================================
# 1. RETRIEVE RELEVANT DOCUMENT CHUNKS
# ==========================================

def retrieve_documents(question, top_k=5):

    results = qdrant_search(
        query=question,
        limit=top_k
    )

    return results


# ==========================================
# 2. GENERATE ANSWER
# ==========================================

def generate_answer(question, retrieved_documents):

    answer, sources = answer_from_context(
        question,
        retrieved_documents
    )

    return answer, sources


# ==========================================
# 3. COMPLETE NAIVE RAG PIPELINE
# ==========================================

def ask_naive(question, top_k=5):

    # Step 1: Retrieve relevant chunks
    retrieved = retrieve_documents(
        question,
        top_k
    )

    # Step 2: Generate answer using retrieved chunks
    answer, sources = generate_answer(
        question,
        retrieved
    )

    # Step 3: Return results
    return {

        "answer": answer,

        "sources": sources,

        "retrieved": retrieved
    }
