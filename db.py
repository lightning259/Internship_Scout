import json
import sqlite3
from pathlib import Path

DB_PATH = Path("data/scout.db")


def get_conn() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with get_conn() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS jobs (
                url TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                company TEXT NOT NULL,
                location TEXT,
                match_score REAL,
                llm_score INTEGER,
                cosine_sim REAL,
                matching_skills TEXT,
                missing_skills TEXT,
                explanation TEXT,
                status TEXT DEFAULT 'Pending'
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS llm_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                model TEXT NOT NULL,
                operation TEXT,
                prompt_tokens INTEGER DEFAULT 0,
                output_tokens INTEGER DEFAULT 0,
                latency_ms REAL DEFAULT 0.0
            )
            """
        )


def get_cached_urls() -> set[str]:
    init_db()
    with get_conn() as conn:
        rows = conn.execute("SELECT url FROM jobs").fetchall()
        return {r["url"] for r in rows}


def upsert_job(job: dict) -> None:
    init_db()
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO jobs (
                url, title, company, location, match_score, llm_score,
                cosine_sim, matching_skills, missing_skills, explanation
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(url) DO UPDATE SET
                match_score=excluded.match_score,
                llm_score=excluded.llm_score,
                cosine_sim=excluded.cosine_sim,
                matching_skills=excluded.matching_skills,
                missing_skills=excluded.missing_skills,
                explanation=excluded.explanation
            """,
            (
                job["url"],
                job["title"],
                job["company"],
                job.get("location", "Unknown"),
                job["match_score"],
                job.get("llm_score", 0),
                job.get("cosine_sim", 0.0),
                json.dumps(job.get("matching_skills", [])),
                json.dumps(job.get("missing_skills", [])),
                job.get("explanation", ""),
            ),
        )


def get_all_jobs() -> list[dict]:
    init_db()
    with get_conn() as conn:
        rows = conn.execute("SELECT * FROM jobs ORDER BY match_score DESC").fetchall()
        result = []
        for r in rows:
            d = dict(r)
            d["matching_skills"] = json.loads(d["matching_skills"] or "[]")
            d["missing_skills"] = json.loads(d["missing_skills"] or "[]")
            result.append(d)
        return result


def set_job_status(url: str, status: str) -> None:
    init_db()
    with get_conn() as conn:
        conn.execute("UPDATE jobs SET status = ? WHERE url = ?", (status or "Pending", url))


def log_llm_call(
    model: str, operation: str, prompt_tokens: int, output_tokens: int, latency_ms: float
) -> None:
    init_db()
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO llm_logs (model, operation, prompt_tokens, output_tokens, latency_ms)
            VALUES (?, ?, ?, ?, ?)
            """,
            (model, operation, prompt_tokens, output_tokens, latency_ms),
        )


def get_telemetry_summary() -> dict:
    init_db()
    with get_conn() as conn:
        row = conn.execute(
            """
            SELECT
                COUNT(*) AS total_calls,
                COALESCE(SUM(prompt_tokens), 0) AS total_prompt_tokens,
                COALESCE(SUM(output_tokens), 0) AS total_output_tokens,
                COALESCE(AVG(latency_ms), 0.0) AS avg_latency_ms
            FROM llm_logs
            """
        ).fetchone()
        return dict(row)
