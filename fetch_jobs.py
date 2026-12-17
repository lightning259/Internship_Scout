import json
import re
import urllib.request

GREENHOUSE_URL = "https://boards-api.greenhouse.io/v1/boards/{company}/jobs?content=true"


def fetch_greenhouse_jobs(company: str) -> list[dict]:
    """Fetch all public job postings for a company from Greenhouse."""
    url = GREENHOUSE_URL.format(company=company)
    with urllib.request.urlopen(url, timeout=15) as response:
        data = json.loads(response.read().decode("utf-8"))
    return data.get("jobs", [])


def filter_internships(jobs: list[dict], company: str) -> list[dict]:
    """Filter for internship roles and normalize into a clean schema."""
    internships = []
    for job in jobs:
        title = job.get("title", "")
        if not re.search(r"\bintern(ship)?s?\b", title, re.IGNORECASE):
            continue

        internships.append(
            {
                "title": title,
                "company": company,
                "location": job.get("location", {}).get("name", "Unknown"),
                "url": job.get("absolute_url", ""),
                "description": job.get("content",""),
            }
        )
    return internships


if __name__ == "__main__":
    company = "stripe"
    all_jobs = fetch_greenhouse_jobs(company)
    internships = filter_internships(all_jobs, company)

    print(f"Found {len(internships)} internship(s) at {company}:\n")
    for i, job in enumerate(internships[:5], start=1):
        print(f"{i}. {job['title']}")
        print(f"   Location: {job['location']}")
        print(f"   URL:      {job['url']}\n")
