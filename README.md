# AI Internship Scout (`InternshipScout`)

An end-to-end AI engineering project that ingests real internship postings, performs **two-stage semantic retrieval + LLM reranking**, computes **hybrid match scores** with explainable skill-gap analysis, logs **SQLite token/latency telemetry**, and closes the **Human-in-the-Loop (HITL)** evaluation loop.

## Architecture & Engineering Highlights
- **Ingestion & Pre-filtering (`fetch_jobs.py`):** Pulls live postings from Greenhouse public JSON APIs and applies a deterministic regex pre-filter (`\bintern(ship)?s?\b`) before any LLM call.
- **Two-Stage Retrieval + Reranking (`run_pipeline.py`, `llm_utils.py`):**
  1. **Stage 1 (Retrieval):** Embeds the resume and uncached postings with `text-embedding-004` and ranks by cosine similarity.
  2. **Stage 2 (Reranking):** Sends only the top-K candidates to Gemini Structured Outputs (`Pydantic` schemas) for skill extraction and match reasoning.
- **Hybrid Scoring (`llm_utils.py`):** Combines LLM rubric score (50%), embedding cosine similarity (30%), and exact required-skill overlap (20%).
- **Resilience & Observability (`llm_utils.py`, `db.py`):** Exponential backoff with jitter on `429`/`503` errors, SQLite persistence (`data/scout.db`), and per-call token/latency telemetry (`/api/telemetry`).
- **HITL Evaluation & Calibration (`evaluate.py`, `eval_from_feedback.py`, `calibrate.py`):** Converts UI `Apply`/`Reject` feedback into a golden dataset, measures Precision/Recall/Accuracy/Latency, and grid-searches hybrid weights for maximum F1.
- **Automated Testing & CI (`tests/`, `.github/workflows/ci.yml`):** Unit and FastAPI integration tests run automatically via `pytest` on every push to `main`.

## Local Host Setup

1. **Create and activate a virtual environment** (Windows PowerShell):
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```

2. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```

3. **Configure your API key:**
   Create a `.env` file in the project root:
   ```env
   GEMINI_API_KEY=your_gemini_api_key_here
   ```

4. **Start the local server:**
   ```powershell
   uvicorn server:app --reload
   ```
   Open **http://127.0.0.1:8000** in your browser.

## Useful Commands
```powershell
pytest -v                      # Run unit & API integration tests
python run_pipeline.py         # Run two-stage scout pipeline
python eval_from_feedback.py   # Build eval set from UI feedback & evaluate
python calibrate.py            # Grid-search hybrid scoring weights for F1
```
