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
