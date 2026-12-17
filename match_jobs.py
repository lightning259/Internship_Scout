import os
from pathlib import Path
from dotenv import load_dotenv
from google import genai
from pydantic import BaseModel

from fetch_jobs import fetch_greenhouse_jobs, filter_internships
from extract_skills import JobExtraction, extract_job_skills
from llm_utils import generate_with_retry

load_dotenv()


class JobMatch(BaseModel):
    match_score: int  # 1 to 10
    matching_skills: list[str]
    missing_skills: list[str]
    relevant_projects: list[str]
    explanation: str


def match_job_to_resume(
    client: genai.Client,
    title: str,
    extracted: JobExtraction,
    resume_text: str,
) -> JobMatch:
    """Compare extracted job requirements against a resume and explain the fit."""
    prompt = f"""
    Compare this internship role against the candidate's resume.
    Score the match from 1 (poor) to 10 (excellent), list matching skills,
    list missing skills (skill gaps), highlight relevant projects from the resume,
    and provide a concise explanation.

    Job Title: {title}
    Role Type: {extracted.role_type}
    Required Skills: {extracted.required_skills}
    Nice-to-Have Skills: {extracted.nice_to_have_skills}

    Candidate Resume:
    {resume_text}
    """
    return generate_with_retry(
        client=client,
        model="gemini-3.5-flash-lite",
        contents=prompt,
        response_schema=JobMatch,
    )


if __name__ == "__main__":
    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
    resume_text = Path("resume.txt").read_text(encoding="utf-8")

    jobs = filter_internships(fetch_greenhouse_jobs("stripe"), "stripe")
    sample = jobs[0]

    print(f"Analyzing match for: {sample['title']}\n")
    extracted = extract_job_skills(client, sample["title"], sample["description"])
    match = match_job_to_resume(client, sample["title"], extracted, resume_text)
    print(match.model_dump_json(indent=2))
