
# ==========================================
# ADVANCED RETRIEVAL AUGMENTED GENERATION
# ==========================================

import math

from rank_bm25 import BM25Okapi

from rag_utils import (
    generate_embeddings,
    get_all_chunks,
    groq_chat,
    qdrant_search,
    answer_from_context,
    tokenize
)


# ==========================================
# 1. QUERY REWRITING
# ==========================================

def rewrite_query(question):

    try:

        rewritten_query = groq_chat(

            """
            You are a search query optimization assistant.

            Rewrite the user's research question into
            a concise and effective document search query.

            Return only the rewritten query.
            Do not answer the question.
            """,

            question

        )

        return rewritten_query.strip().strip('"')

    except Exception:

        return question


# ==========================================
# 2. SEMANTIC RETRIEVAL
# ==========================================

def semantic_retrieval(question, top_k=10):

    results = qdrant_search(

        query=question,

        limit=top_k

    )

    return results


# ==========================================
# 3. KEYWORD RETRIEVAL USING BM25
# ==========================================

def keyword_retrieval(question, top_k=10):

    # Retrieve all indexed document chunks

    documents = get_all_chunks()

    if not documents:

        return []

    # Extract text from chunks

    corpus = [

        tokenize(
            item.get("payload", {}).get("text", "")
        )

        for item in documents

    ]

    # Create BM25 model

    bm25 = BM25Okapi(corpus)

    # Tokenize search query

    query_tokens = tokenize(question)

    # Calculate BM25 scores

    scores = bm25.get_scores(query_tokens)

    # Sort documents by relevance score

    ranked_indices = sorted(

        range(len(scores)),

        key=lambda index: scores[index],

        reverse=True

    )

    results = []

    for index in ranked_indices:

        if scores[index] <= 0:

            continue

        results.append(documents[index])

        if len(results) >= top_k:

            break

    return results


# ==========================================
# 4. RECIPROCAL RANK FUSION
# ==========================================

def reciprocal_rank_fusion(
    semantic_results,
    keyword_results,
    k=60
):

    scores = {}

    point_lookup = {}

    # Combine semantic and keyword rankings

    for ranked_list in [
        semantic_results,
        keyword_results
    ]:

        for rank, point in enumerate(
            ranked_list,
            start=1
        ):

            point_id = str(point["id"])

            point_lookup[point_id] = point

            score = 1 / (k + rank)

            scores[point_id] = (
                scores.get(point_id, 0) + score
            )

    # Sort by combined RRF score

    ranked_ids = sorted(

        scores,

        key=scores.get,

        reverse=True

    )

    return [

        point_lookup[point_id]

        for point_id in ranked_ids

    ]


# ==========================================
# 5. RERANKING
# ==========================================

def rerank_documents(
    question,
    candidates,
    top_k=5
):

    if not candidates:

        return []

    # Extract candidate text

    texts = [

        item.get("payload", {}).get("text", "")

        for item in candidates

    ]

    # Generate query embedding

    query_vector = generate_embeddings(

        [question],

        "RETRIEVAL_QUERY"

    )[0]

    # Generate document embeddings

    document_vectors = generate_embeddings(

        texts,

        "RETRIEVAL_DOCUMENT"

    )

    # Calculate cosine similarity

    def cosine_similarity(a, b):

        dot_product = sum(

            x * y

            for x, y in zip(a, b)

        )

        norm_a = math.sqrt(

            sum(x * x for x in a)

        )

        norm_b = math.sqrt(

            sum(x * x for x in b)

        )

        if norm_a == 0 or norm_b == 0:

            return 0

        return dot_product / (norm_a * norm_b)

    scored_documents = []

    for document, vector in zip(
        candidates,
        document_vectors
    ):

        score = cosine_similarity(
            query_vector,
            vector
        )

        new_document = dict(document)

        new_document["rerank_score"] = score

        scored_documents.append(new_document)

    # Sort by relevance score

    scored_documents.sort(

        key=lambda item: item["rerank_score"],

        reverse=True

    )

    return scored_documents[:top_k]


# ==========================================
# 6. COMPLETE ADVANCED RAG PIPELINE
# ==========================================

def ask_advanced(question, top_k=5):

    # STEP 1: Rewrite query

    rewritten_query = rewrite_query(question)

    # STEP 2: Semantic retrieval

    semantic_results = semantic_retrieval(
        rewritten_query,
        top_k=10
    )

    # STEP 3: Keyword retrieval

    keyword_results = keyword_retrieval(
        rewritten_query,
        top_k=10
    )

    # STEP 4: Combine rankings using RRF

    combined_results = reciprocal_rank_fusion(

        semantic_results,

        keyword_results

    )

    # STEP 5: Rerank candidate documents

    reranked_results = rerank_documents(

        question,

        combined_results[:20],

        top_k=top_k

    )

    # STEP 6: Generate answer

    answer, sources = answer_from_context(

        question,

        reranked_results

    )

    # STEP 7: Return complete results

    return {

        "answer": answer,

        "sources": sources,

        "retrieved": reranked_results,

        "rewritten_query": rewritten_query

    }
