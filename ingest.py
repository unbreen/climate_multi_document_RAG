
import os
import time
import uuid
from pathlib import Path

import fitz
import requests
from dotenv import load_dotenv
from google import genai
from google.genai import types


# --------------------------------------------------
# 1. LOAD API KEYS
# --------------------------------------------------

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")

if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY is missing from .env")

if not QDRANT_URL or not QDRANT_API_KEY:
    raise ValueError("QDRANT_URL or QDRANT_API_KEY is missing from .env")


# --------------------------------------------------
# 2. PROJECT SETTINGS
# --------------------------------------------------

COLLECTION = "climate_multi_document"

DOCUMENT_FOLDER = Path("documents")

EMBEDDING_MODEL = "gemini-embedding-001"
VECTOR_SIZE = 1536

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150

BATCH_SIZE = 5

client = genai.Client(api_key=GEMINI_API_KEY)


# --------------------------------------------------
# 3. EXTRACT TEXT FROM ALL PDF DOCUMENTS
# --------------------------------------------------

def extract_documents():

    all_chunks = []

    pdf_files = sorted(DOCUMENT_FOLDER.glob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError(
            "No PDF files found in the documents folder."
        )

    print(f"\nFound {len(pdf_files)} PDF documents.")

    for pdf_path in pdf_files:

        print(f"\nReading: {pdf_path.name}")

        pdf = fitz.open(pdf_path)

        document_chunk_count = 0

        for page_number, page in enumerate(pdf, start=1):

            text = page.get_text("text")

            if not text or not text.strip():
                print(
                    f"Warning: No extractable text on "
                    f"page {page_number} of {pdf_path.name}"
                )
                continue

            text = " ".join(text.split())

            start = 0

            while start < len(text):

                end = start + CHUNK_SIZE

                chunk_text = text[start:end].strip()

                if chunk_text:
                    all_chunks.append({
                        "text": chunk_text,
                        "source": pdf_path.name,
                        "page": page_number
                    })

                    document_chunk_count += 1

                start += CHUNK_SIZE - CHUNK_OVERLAP

        pdf.close()

        print(
            f"Extracted {document_chunk_count} chunks "
            f"from {pdf_path.name}"
        )

    if not all_chunks:
        raise ValueError(
            "No text was extracted from the PDF documents."
        )

    print(f"\nTotal chunks extracted: {len(all_chunks)}")

    return all_chunks


# --------------------------------------------------
# 4. CREATE EMBEDDINGS USING GEMINI
# --------------------------------------------------

def create_embeddings(texts):

    for attempt in range(3):

        try:

            response = client.models.embed_content(
                model=EMBEDDING_MODEL,
                contents=texts,
                config=types.EmbedContentConfig(
                    task_type="RETRIEVAL_DOCUMENT",
                    output_dimensionality=VECTOR_SIZE
                )
            )

            embeddings = [
                item.values for item in response.embeddings
            ]

            return embeddings

        except Exception as error:

            print(f"Embedding error: {error}")

            if attempt == 2:
                raise

            wait_time = 30 * (attempt + 1)

            print(f"Retrying in {wait_time} seconds...")
            time.sleep(wait_time)


# --------------------------------------------------
# 5. CREATE QDRANT COLLECTION
# --------------------------------------------------

def create_collection():

    headers = {
        "api-key": QDRANT_API_KEY,
        "Content-Type": "application/json"
    }

    base_url = QDRANT_URL.rstrip("/")

    # Delete only the new project's collection if it exists

    check_url = f"{base_url}/collections/{COLLECTION}"

    check_response = requests.get(
        check_url,
        headers=headers,
        timeout=30
    )

    if check_response.status_code == 200:

        print(f"\nDeleting existing collection: {COLLECTION}")

        delete_response = requests.delete(
            check_url,
            headers=headers,
            timeout=30
        )

        delete_response.raise_for_status()

    elif check_response.status_code != 404:

        check_response.raise_for_status()

    # Create a fresh collection

    create_url = f"{base_url}/collections/{COLLECTION}"

    data = {
        "vectors": {
            "size": VECTOR_SIZE,
            "distance": "Cosine"
        }
    }

    response = requests.put(
        create_url,
        headers=headers,
        json=data,
        timeout=30
    )

    response.raise_for_status()

    print(f"Collection created: {COLLECTION}")


# --------------------------------------------------
# 6. UPLOAD VECTORS TO QDRANT
# --------------------------------------------------

def upload_to_qdrant(chunks):

    headers = {
        "api-key": QDRANT_API_KEY,
        "Content-Type": "application/json"
    }

    base_url = QDRANT_URL.rstrip("/")

    upload_url = (
        f"{base_url}/collections/{COLLECTION}/points?wait=true"
    )

    total_chunks = len(chunks)

    for start in range(0, total_chunks, BATCH_SIZE):

        batch = chunks[start:start + BATCH_SIZE]

        texts = [item["text"] for item in batch]

        print(
            f"\nCreating embeddings for chunks "
            f"{start + 1} to {start + len(batch)} "
            f"of {total_chunks}"
        )

        embeddings = create_embeddings(texts)

        points = []

        for chunk, embedding in zip(batch, embeddings):

            point = {
                "id": str(uuid.uuid4()),
                "vector": embedding,
                "payload": {
                    "text": chunk["text"],
                    "source": chunk["source"],
                    "page": chunk["page"]
                }
            }

            points.append(point)

        response = requests.put(
            upload_url,
            headers=headers,
            json={"points": points},
            timeout=120
        )

        response.raise_for_status()

        print(
            f"Uploaded {start + len(batch)} "
            f"of {total_chunks} chunks."
        )

        # Small pause between embedding batches

        if start + BATCH_SIZE < total_chunks:
            time.sleep(2)

    print("\nAll vectors uploaded successfully!")


# --------------------------------------------------
# 7. VERIFY COLLECTION
# --------------------------------------------------

def verify_collection():

    headers = {
        "api-key": QDRANT_API_KEY
    }

    url = (
        f"{QDRANT_URL.rstrip('/')}"
        f"/collections/{COLLECTION}"
    )

    response = requests.get(
        url,
        headers=headers,
        timeout=30
    )

    response.raise_for_status()

    result = response.json()

    points_count = result["result"].get("points_count", 0)

    print("\n----------------------------------")
    print("INGESTION COMPLETED")
    print("----------------------------------")
    print(f"Collection: {COLLECTION}")
    print(f"Total vectors: {points_count}")
    print("----------------------------------")


# --------------------------------------------------
# 8. MAIN PROGRAM
# --------------------------------------------------

def main():

    print("\nStarting multi-document RAG ingestion...")

    chunks = extract_documents()

    create_collection()

    upload_to_qdrant(chunks)

    verify_collection()


if __name__ == "__main__":
    main()
