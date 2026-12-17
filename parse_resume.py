import os
import sys
from pathlib import Path
from dotenv import load_dotenv
from google import genai
from pydantic import BaseModel
from pypdf import PdfReader
from docx import Document

from llm_utils import generate_with_retry

load_dotenv()


class ResumeProfile(BaseModel):
    skills: list[str]
    projects: list[str]
    experience: list[str]


def extract_text_from_file(file_path: Path) -> str:
    """Extract raw text from a .pdf, .docx, or .txt resume."""
    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(file_path)
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    if suffix == ".docx":
        doc = Document(file_path)
        return "\n".join(p.text for p in doc.paragraphs)
    if suffix == ".txt":
        return file_path.read_text(encoding="utf-8")
    raise ValueError(f"Unsupported file type: {suffix}. Use .pdf, .docx, or .txt.")


def parse_resume(file_path: str, output_path: str = "resume.txt") -> None:
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Resume file not found: {file_path}")

    raw_text = extract_text_from_file(path)
    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

    prompt = f"""
    Extract the candidate's technical skills, key projects (with brief descriptions),
    and relevant experience from this resume.

    Resume text:
    {raw_text}
    """
    profile = generate_with_retry(
        client=client,
        model="gemini-3.5-flash-lite",
        contents=prompt,
        response_schema=ResumeProfile,
    )

    formatted = (
        f"Skills: {', '.join(profile.skills)}\n\n"
        f"Projects:\n" + "\n".join(f"- {p}" for p in profile.projects) + "\n\n"
        f"Experience:\n" + "\n".join(f"- {e}" for e in profile.experience) + "\n"
    )
    Path(output_path).write_text(formatted, encoding="utf-8")
    print(f"Successfully parsed {path.name} -> {output_path}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python parse_resume.py <path_to_resume.pdf|docx|txt>")
        sys.exit(1)
    parse_resume(sys.argv[1])
