import os
from dotenv import load_dotenv
from google import genai
from pydantic import BaseModel

from fetch_jobs import fetch_greenhouse_jobs, filter_internships

load_dotenv()


class JobExtraction(BaseModel):
    role_type: str
    required_skills: list[str]
    nice_to_have_skills: list[str]


def extract_job_skills(client: genai.Client, title: str, description: str) -> JobExtraction:
    """Use Gemini Structured Outputs to extract skills from a job description."""
    prompt = f"""
    Extract structured information from this internship posting.
    Title: {title}
    Description:
    {description}
    """
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config={
            "response_mime_type": "application/json",
            "response_schema": JobExtraction,
        },
    )
    return response.parsed


if __name__ == "__main__":
    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

    jobs = filter_internships(fetch_greenhouse_jobs("stripe"), "stripe")
    sample = jobs[0]

    print(f"Extracting skills for: {sample['title']}\n")
    result = extract_job_skills(client, sample["title"], sample["description"])
    print(result.model_dump_json(indent=2))
