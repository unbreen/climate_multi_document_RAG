
# Climate Multi-Document RAG Chatbot

## Project Overview

This project develops a Multi-Document Retrieval-Augmented Generation (RAG) chatbot for climate-related research.

It uses three PDF documents to retrieve relevant information and generate research-based answers.

The main objective is to implement and compare two RAG architectures:

1. Naive RAG
2. Advanced RAG

The application provides an interactive interface through Streamlit and stores document embeddings in Qdrant Cloud.

## Research Documents

The knowledge base contains three PDF documents:

1. Climate Vulnerability Research Paper
2. Climate and Development Report
3. State and Trends of Carbon Pricing 2026 Report

The documents are processed, divided into text chunks, and stored as vector embeddings.

## Technologies Used

- Python
- Streamlit
- Google Gemini API
- Gemini Embedding Model
- Groq API
- Qdrant Cloud
- PyMuPDF
- BM25
- Pandas

## RAG Architectures

### 1. Naive RAG

Naive RAG follows a basic retrieval and generation pipeline.

Process:

1. User submits a question.
2. Gemini converts the question into an embedding.
3. Qdrant retrieves the top five relevant document chunks.
4. Retrieved context is passed to the Groq language model.
5. The model generates an answer with document references.

### 2. Advanced RAG

Advanced RAG introduces additional retrieval and ranking techniques.

Process:

1. Query rewriting
2. Semantic retrieval using Qdrant
3. Keyword retrieval using BM25
4. Reciprocal Rank Fusion (RRF)
5. Embedding-based reranking
6. Answer generation using Groq

## System Architecture

User Question
      |
      v
RAG Architecture Selection
      |
      +----------------------+
      |                      |
      v                      v
   Naive RAG             Advanced RAG
      |                      |
      v                      v
 Gemini Embedding       Query Rewriting
      |                      |
      v                 +----+----+
 Qdrant Search          |         |
      |                 v         v
      |              Semantic   BM25
      |              Retrieval  Retrieval
      |                 |         |
      |                 +----+----+
      |                      |
      |                      v
      |                  RRF Fusion
      |                      |
      |                      v
      |                   Reranking
      |                      |
      +----------+-----------+
                 |
                 v
          Groq LLM
                 |
                 v
       Answer with Sources

## Evaluation Metrics

The project includes an evaluation module to compare both approaches.

The evaluation metrics are:

- Precision@5
- Recall@5
- Mean Reciprocal Rank (MRR)
- Average Response Time

The same evaluation questions are used for both approaches to support a fair comparison.

Retrieval relevance labels must be checked against the original documents before reporting final academic results.

## Project Structure

climate_multi_document_RAG/

    app.py
    ingest.py
    rag_utils.py
    naive_rag.py
    advanced_rag.py
    evaluation.py
    requirements.txt
    README.md
    .gitignore

    documents/
        paper1_climate_vulnerability.pdf
        paper2_climate_development.pdf
        paper3_carbon_pricing_2026.pdf

## Installation

### 1. Clone the repository

git clone YOUR_GITHUB_REPOSITORY_URL

### 2. Create a virtual environment

python -m venv venv

### 3. Activate the environment

Windows PowerShell:

venv\Scripts\Activate.ps1

### 4. Install dependencies

python -m pip install -r requirements.txt

### 5. Configure API keys

Create a file named .env in the project root.

Add your own credentials:

GEMINI_API_KEY=your_gemini_api_key
GROQ_API_KEY=your_groq_api_key
QDRANT_URL=your_qdrant_url
QDRANT_API_KEY=your_qdrant_api_key

Never upload your .env file to GitHub.

### 6. Run document ingestion

python ingest.py

### 7. Launch the application

python -m streamlit run app.py

## Application Features

- Multi-document question answering
- Naive RAG architecture
- Advanced RAG architecture
- Semantic and keyword retrieval
- Source document references
- Page-level citations
- Evaluation dashboard
- Performance comparison

## Limitations

- API usage is subject to Gemini and Groq rate limits.
- Retrieval evaluation depends on manually verified relevance labels.
- Embedding-based reranking is not the same as cross-encoder reranking.
- Generated answers require verification against original research documents.

## Author

Unbreen Arif

Climate Multi-Document RAG Research Project
