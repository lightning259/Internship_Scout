import math
import random
import time
from google import genai
from google.genai.errors import APIError
from pydantic import BaseModel

from db import log_llm_call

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
            start = time.perf_counter()
            response = client.models.generate_content(
                model=model,
                contents=contents,
                config={
                    "response_mime_type": "application/json",
                    "response_schema": response_schema,
                },
            )
            latency_ms = (time.perf_counter() - start) * 1000
            usage = getattr(response, "usage_metadata", None)
            prompt_tokens = getattr(usage, "prompt_token_count", 0) or 0
            output_tokens = getattr(usage, "candidates_token_count", 0) or 0
            log_llm_call(model, response_schema.__name__, prompt_tokens, output_tokens, latency_ms)
            return response.parsed
        except APIError as e:
            if e.code not in RETRYABLE_STATUS_CODES or attempt == max_retries:
                raise
            delay = base_delay * (2**attempt) + random.uniform(0, 1)
            print(f"API returned {e.code}. Retrying in {delay:.2f}s (attempt {attempt + 1}/{max_retries})...")
            time.sleep(delay)


def get_embedding(
    client: genai.Client,
    text: str,
    model: str = "gemini-embedding-001",
    max_retries: int = 3,
) -> list[float]:
    """Generate an embedding vector with retry on 429/503."""
    for attempt in range(max_retries + 1):
        try:
            response = client.models.embed_content(model=model, contents=text[:2000])
            return response.embeddings[0].values
        except APIError as e:
            if e.code not in RETRYABLE_STATUS_CODES or attempt == max_retries:
                raise
            delay = 20.0 * (attempt + 1) + random.uniform(0, 2)
            print(f"Embedding API returned {e.code}. Retrying in {delay:.1f}s...")
            time.sleep(delay)


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute cosine similarity between two embedding vectors."""
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def compute_hybrid_score(
    llm_score: int,
    cosine_sim: float,
    resume_text: str,
    required_skills: list[str],
    weights: tuple[float, float, float] = (0.5, 0.3, 0.2),
) -> float:
    """Combine LLM score, embedding similarity, and exact skill overlap into a 0-10 score."""
    w_llm, w_sim, w_overlap = weights
    llm_norm = max(0.0, min(1.0, llm_score / 10.0))
    sim_norm = max(0.0, min(1.0, cosine_sim))

    if required_skills:
        resume_lower = resume_text.lower()
        matched = sum(1 for s in required_skills if s.lower() in resume_lower)
        overlap = matched / len(required_skills)
    else:
        overlap = 0.0

    return round(10.0 * (w_llm * llm_norm + w_sim * sim_norm + w_overlap * overlap), 1)
