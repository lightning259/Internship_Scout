import json
from pathlib import Path
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from db import DB_PATH, get_all_jobs, get_telemetry_summary, set_job_status
from parse_resume import parse_resume
from run_pipeline import run_pipeline

FEEDBACK_PATH = Path("data/feedback.json")

app = FastAPI(title="AI Internship Scout")
app.mount("/static", StaticFiles(directory="static"), name="static")


class FeedbackRequest(BaseModel):
    url: str
    status: str  # "Apply", "KIV", "Reject", or ""


def load_feedback() -> dict[str, str]:
    if FEEDBACK_PATH.exists():
        return json.loads(FEEDBACK_PATH.read_text(encoding="utf-8"))
    return {}


def save_feedback(feedback: dict[str, str]) -> None:
    FEEDBACK_PATH.parent.mkdir(parents=True, exist_ok=True)
    FEEDBACK_PATH.write_text(json.dumps(feedback, indent=2), encoding="utf-8")


@app.get("/")
def serve_index():
    return FileResponse("static/index.html")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/api/jobs")
def get_jobs():
    return {"jobs": get_all_jobs()}


@app.get("/api/telemetry")
def get_telemetry():
    return get_telemetry_summary()


@app.post("/api/feedback")
def update_feedback(req: FeedbackRequest):
    set_job_status(req.url, req.status)
    return {"ok": True, "status": req.status}


@app.post("/api/upload-resume")
async def upload_resume(file: UploadFile = File(...)):
    temp_path = Path("data") / file.filename
    temp_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path.write_bytes(await file.read())
    parse_resume(str(temp_path), "resume.txt")
    if DB_PATH.exists():
        DB_PATH.unlink()
    return {"ok": True, "filename": file.filename}


@app.post("/api/scout")
def trigger_scout():
    run_pipeline()
    return {"ok": True}
