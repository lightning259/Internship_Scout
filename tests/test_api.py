from fastapi.testclient import TestClient
import pytest

import db
from server import app

client = TestClient(app)


@pytest.fixture(autouse=True)
def temp_db(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "test_scout.db")
    db.init_db()


def test_health():
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json() == {"status": "ok"}


def test_get_jobs_empty():
    res = client.get("/api/jobs")
    assert res.status_code == 200
    assert res.json() == {"jobs": []}


def test_get_telemetry_empty():
    res = client.get("/api/telemetry")
    assert res.status_code == 200
    data = res.json()
    assert data["total_calls"] == 0


def test_feedback_roundtrip():
    db.upsert_job({
        "url": "https://example.com/job/1",
        "title": "AI Intern",
        "company": "stripe",
        "location": "Remote",
        "match_score": 8.5,
        "explanation": "Strong match",
    })

    res = client.post("/api/feedback", json={"url": "https://example.com/job/1", "status": "Apply"})
    assert res.status_code == 200
    assert res.json()["status"] == "Apply"

    jobs = client.get("/api/jobs").json()["jobs"]
    assert jobs[0]["status"] == "Apply"
