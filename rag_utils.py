
import os
import re
import time
import requests

from functools import lru_cache
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")

COLLECTION = "climate_multi_document"
EMBEDDING_MODEL = "gemini-embedding-001"
VECTOR_SIZE = 1536
GROQ_MODEL = "openai/gpt-oss-20b"


def check_settings():

    settings = {
        "GEMINI_API_KEY": GEMINI_API_KEY,
        "GROQ_API_KEY": GROQ_API_KEY,
        "QDRANT_URL": QDRANT_URL,
        "QDRANT_API_KEY": QDRANT_API_KEY
    }

    missing = [
        name for name, value in settings.items()
        if not value
    ]

    if missing:
        raise ValueError(
            "Missing settings in .env: " + ", ".join(missing)
        )


def qdrant_headers():

    check_settings()

    return {
        "api-key": QDRANT_API_KEY,
        "Content-Type": "application/json"
    }


# ==========================================
# GEMINI EMBEDDINGS WITH RETRY
# ==========================================

def generate_embeddings(texts, task_type):

    check_settings()

    client = genai.Client(api_key=GEMINI_API_KEY)

    for attempt in range(5):

        try:

            response = client.models.embed_content(

                model=EMBEDDING_MODEL,

                contents=texts,

                config=types.EmbedContentConfig(

                    task_type=task_type,

                    output_dimensionality=VECTOR_SIZE

                )
            )

            return [
                item.values
                for item in response.embeddings
            ]

        except Exception as error:

            error_message = str(error)

            if (
                "429" in error_message
                or "RESOURCE_EXHAUSTED" in error_message
            ):

                if attempt == 4:
                    raise

                wait_time = 35

                print(
                    f"Gemini quota reached. "
                    f"Waiting {wait_time} seconds..."
                )

                time.sleep(wait_time)

            else:

                raise


def embed_query(query):

    return generate_embeddings(
        [query],
        "RETRIEVAL_QUERY"
    )[0]


# ==========================================
# QDRANT SEMANTIC SEARCH
# ==========================================

def qdrant_search(query, limit=5):

    vector = embed_query(query)

    url = (
        f"{QDRANT_URL.rstrip('/')}"
        f"/collections/{COLLECTION}/points/search"
    )

    response = requests.post(

        url,

        headers=qdrant_headers(),

        json={
            "vector": vector,
            "limit": limit,
            "with_payload": True
        },

        timeout=60
    )

    response.raise_for_status()

    return response.json().get("result", [])


# ==========================================
# RETRIEVE ALL DOCUMENT CHUNKS
# ==========================================

@lru_cache(maxsize=1)

def get_all_chunks():

    url = (
        f"{QDRANT_URL.rstrip('/')}"
        f"/collections/{COLLECTION}/points/scroll"
    )

    offset = None

    all_points = []

    while True:

        body = {
            "limit": 200,
            "with_payload": True
        }

        if offset is not None:
            body["offset"] = offset

        response = requests.post(

            url,

            headers=qdrant_headers(),

            json=body,

            timeout=60
        )

        response.raise_for_status()

        result = response.json().get("result", {})

        points = result.get("points", [])

        all_points.extend(points)

        offset = result.get("next_page_offset")

        if offset is None or not points:
            break

    return all_points


# ==========================================
# GROQ ANSWER GENERATION
# ==========================================

def groq_chat(system_prompt, user_prompt):

    check_settings()

    url = (
        "https://api.groq.com/openai/v1/chat/completions"
    )

    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json"
    }

    data = {

        "model": GROQ_MODEL,

        "temperature": 0.2,

        "messages": [

            {
                "role": "system",
                "content": system_prompt
            },

            {
                "role": "user",
                "content": user_prompt
            }

        ]
    }

    for attempt in range(5):

        response = requests.post(

            url,

            headers=headers,

            json=data,

            timeout=120
        )

        if response.status_code == 429:

            if attempt == 4:
                response.raise_for_status()

            wait_time = 35

            print(
                f"Groq rate limit reached. "
                f"Waiting {wait_time} seconds..."
            )

            time.sleep(wait_time)

            continue

        response.raise_for_status()

        return (
            response.json()["choices"][0]
            ["message"]["content"].strip()
        )

    raise RuntimeError("Groq request failed after retries.")


# ==========================================
# PREPARE DOCUMENT CONTEXT
# ==========================================

def make_context(results):

    context = []

    for index, item in enumerate(results, start=1):

        payload = item.get("payload", {})

        source = payload.get("source", "Unknown")
        page = payload.get("page", "Unknown")
        text = payload.get("text", "")

        context.append(
            f"[Source {index}: {source}, page {page}]\n{text}"
        )

    return "\n\n".join(context)


# ==========================================
# GENERATE ANSWER
# ==========================================

def answer_from_context(question, results):

    if not results:

        return (
            "No relevant information was found "
            "in the indexed documents."
        ), []

    context = make_context(results)

    system_prompt = """
    You are a careful academic research assistant.

    Answer using only the supplied document excerpts.

    Do not invent facts.

    If the documents do not contain enough information,
    clearly state that.

    Cite sources using [filename, p. X].
    """

    user_prompt = (

        f"Question: {question}\n\n"

        f"Document excerpts:\n{context}\n\n"

        "Give a clear academic answer with source citations."
    )

    answer = groq_chat(
        system_prompt,
        user_prompt
    )

    sources = []

    seen = set()

    for item in results:

        payload = item.get("payload", {})

        source = payload.get("source")
        page = payload.get("page")

        if (source, page) not in seen:

            seen.add((source, page))

            sources.append({

                "source": source,

                "page": page
            })

    return answer, sources


# ==========================================
# TOKENIZATION FOR BM25
# ==========================================

def tokenize(text):

    return re.findall(
        r"[a-zA-Z0-9]+",
        (text or "").lower()
    )
