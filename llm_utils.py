import math
import random
import time
from google import genai
from google.genai.errors import APIError
from pydantic import BaseModel

RETRYABLE_STATUS_CODES = {429, 503}


def generate_with_retry(
    client: genai.Client,
    model: str,
    contents: str,
    response_schema: type[BaseModel],
    max_retries: int = 3,
    base_delay: float = 1.0,
) -> BaseModel:
    """Call Gemini Structured Outputs with exponential backoff + jitter on 429/503."""
    for attempt in range(max_retries + 1):
        try:
            response = client.models.generate_content(
                model=model,
                contents=contents,
                config={
                    "response_mime_type": "application/json",
                    "response_schema": response_schema,
                },
            )
            return response.parsed
        except APIError as e:
            if e.code not in RETRYABLE_STATUS_CODES or attempt == max_retries:
                raise
            delay = base_delay * (2**attempt) + random.uniform(0, 1)
            print(f"API returned {e.code}. Retrying in {delay:.2f}s (attempt {attempt + 1}/{max_retries})...")
            time.sleep(delay)


def get_embedding(client: genai.Client, text: str, model: str = "text-embedding-004") -> list[float]:
    """Generate an embedding vector for semantic similarity retrieval."""
    response = client.models.embed_content(model=model, contents=text[:8000])
    return response.embeddings[0].values


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute cosine similarity between two embedding vectors."""
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)
