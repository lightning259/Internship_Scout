from unittest.mock import MagicMock, patch
import pytest
from google.genai.errors import APIError
from pydantic import BaseModel

from fetch_jobs import filter_internships
from llm_utils import cosine_similarity, generate_with_retry


class DummySchema(BaseModel):
    value: str


def test_filter_internships_excludes_international_and_internals():
    raw_jobs = [
        {"title": "Software Engineer, Intern", "location": {"name": "Remote"}, "absolute_url": "https://a.com/1"},
        {"title": "Backend Engineer, Internationalisation", "location": {"name": "Remote"}, "absolute_url": "https://a.com/2"},
        {"title": "Senior Engineer - Database Engine Internals", "location": {"name": "SF"}, "absolute_url": "https://a.com/3"},
        {"title": "Data Science Internship", "location": {"name": "SG"}, "absolute_url": "https://a.com/4"},
    ]
    result = filter_internships(raw_jobs, "stripe")
    titles = [j["title"] for j in result]
    assert titles == ["Software Engineer, Intern", "Data Science Internship"]


def test_cosine_similarity():
    assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)
    assert cosine_similarity([0.0, 0.0], [1.0, 2.0]) == 0.0


@patch("llm_utils.time.sleep", return_value=None)
def test_generate_with_retry_recovers_on_503(_mock_sleep):
    client = MagicMock()
    err_503 = APIError(503, {"error": {"message": "overloaded"}})
    ok_resp = MagicMock(parsed=DummySchema(value="ok"))
    ok_resp.usage_metadata.prompt_token_count = 10
    ok_resp.usage_metadata.candidates_token_count = 5
    client.models.generate_content.side_effect = [err_503, ok_resp]

    result = generate_with_retry(client, "gemini-3.5-flash-lite", "hi", DummySchema, max_retries=2)
    assert result.value == "ok"
    assert client.models.generate_content.call_count == 2


def test_generate_with_retry_does_not_retry_400():
    client = MagicMock()
    err_400 = APIError(400, {"error": {"message": "bad request"}})
    client.models.generate_content.side_effect = err_400

    with pytest.raises(APIError):
        generate_with_retry(client, "gemini-3.5-flash-lite", "hi", DummySchema, max_retries=2)
    assert client.models.generate_content.call_count == 1
