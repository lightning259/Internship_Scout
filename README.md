# AI Internship Scout

An AI engineering project that fetches real internship postings, normalizes them into a structured schema, performs explainable matching and skill-gap analysis against a resume, and evaluates pipeline quality (precision/recall, latency, and cost).

## V1 Roadmap
1. **Structured Extraction & Normalization** (`fetch_jobs.py`): Pull postings from public JSON APIs and normalize into a clean JSON schema.
2. **Explainable Matching & Skill-Gap Analysis**: Compare postings against a resume, explain why a role matches, and highlight missing skills.
3. **Evaluation Suite**: Measure precision/recall, latency, and cost on a labeled test set (30–50 postings).