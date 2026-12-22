import json
import os
import time
from pathlib import Path
from dotenv import load_dotenv
from google import genai

from db import get_all_jobs, get_cached_urls, get_telemetry_summary, upsert_job
from fetch_jobs import fetch_greenhouse_jobs, filter_internships
from extract_skills import extract_job_skills
from llm_utils import compute_hybrid_score, cosine_similarity, get_embedding
from match_jobs import match_job_to_resume

load_dotenv()

COMPANIES = [
    "stripe",
    "databricks",
    "airbnb",
    "figma",
    "anthropic",
    "cloudflare",
    "reddit",
    "coinbase",
]
CACHE_PATH = Path("data/results.json")
MATCH_THRESHOLD = 7
TOP_K_RETRIEVAL = 20


def load_cache() -> dict[str, dict]:
    if CACHE_PATH.exists():
        return json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    return {}


def save_cache(cache: dict[str, dict]) -> None:
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    CACHE_PATH.write_text(json.dumps(cache, indent=2), encoding="utf-8")


def run_pipeline() -> None:
    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
    resume_text = Path("resume.txt").read_text(encoding="utf-8")
    cached_urls = get_cached_urls()

    all_jobs = []
    for company in COMPANIES:
        try:
            raw = fetch_greenhouse_jobs(company)
            all_jobs.extend(filter_internships(raw, company))
        except Exception as e:
            print(f"Skipping {company}: {e}")

    print(f"Fetched {len(all_jobs)} internship(s) across {COMPANIES}.\n")

    uncached = [j for j in all_jobs if j["url"] not in cached_urls]
    if uncached:
        print(f"Stage 1 (Retrieval): Embedding resume and {len(uncached)} new job(s)...")
        resume_emb = get_embedding(client, resume_text)
        scored_candidates = []
        for job in uncached:
            job_emb = get_embedding(client, f"{job['title']}\n{job['description']}")
            sim = cosine_similarity(resume_emb, job_emb)
            scored_candidates.append((sim, job))
        scored_candidates.sort(key=lambda x: x[0], reverse=True)
        candidates = scored_candidates[:TOP_K_RETRIEVAL]
        print(f"Stage 2 (Reranking): Sending top {len(candidates)} candidate(s) to LLM...\n")
    else:
        candidates = []

    for sim, job in candidates:
        url = job["url"]

        print(f"Processing: {job['title']} ({job['company']})...")
        extracted = extract_job_skills(client, job["title"], job["description"])
        match = match_job_to_resume(client, job["title"], extracted, resume_text)
        hybrid = compute_hybrid_score(
            match.match_score, sim, resume_text, extracted.required_skills
        )

        upsert_job(
            {
                "title": job["title"],
                "company": job["company"],
                "location": job["location"],
                "url": url,
                "match_score": hybrid,
                "llm_score": match.match_score,
                "cosine_sim": round(sim, 3),
                "matching_skills": match.matching_skills,
                "missing_skills": match.missing_skills,
                "explanation": match.explanation,
            }
        )
        time.sleep(8)  # Stay under 15 RPM free-tier limit (2 calls per job)

    ranked = get_all_jobs()
    top_matches = [j for j in ranked if j["match_score"] >= MATCH_THRESHOLD]
    low_matches = [j for j in ranked if j["match_score"] < MATCH_THRESHOLD]

    print(f"\n=== TOP MATCHES ({len(top_matches)}) ===")
    for j in top_matches:
        print(f"[{j['match_score']}/10] {j['title']} @ {j['company']} ({j['location']})")
        print(f"   Why: {j['explanation']}")
        print(f"   Gaps: {', '.join(j['missing_skills']) or 'None'}")
        print(f"   URL: {j['url']}\n")

    print(f"=== LOW MATCHES / SKIPPED ({len(low_matches)}) ===")
    for j in low_matches:
        print(f"[{j['match_score']}/10] {j['title']} @ {j['company']} - {j['url']}")


if __name__ == "__main__":
    run_pipeline()
