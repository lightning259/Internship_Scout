import json
from pathlib import Path
import streamlit as st

from parse_resume import parse_resume
from run_pipeline import CACHE_PATH, MATCH_THRESHOLD, load_cache, run_pipeline

FEEDBACK_PATH = Path("data/feedback.json")

st.set_page_config(page_title="AI Internship Scout", page_icon="🧭", layout="wide")
st.title("🧭 AI Internship Scout")


def load_feedback() -> dict[str, str]:
    if FEEDBACK_PATH.exists():
        return json.loads(FEEDBACK_PATH.read_text(encoding="utf-8"))
    return {}


def save_feedback(feedback: dict[str, str]) -> None:
    FEEDBACK_PATH.parent.mkdir(parents=True, exist_ok=True)
    FEEDBACK_PATH.write_text(json.dumps(feedback, indent=2), encoding="utf-8")


with st.sidebar:
    st.header("1. Upload Resume")
    uploaded = st.file_uploader("PDF, DOCX, or TXT", type=["pdf", "docx", "txt"])
    if uploaded is not None and st.button("Parse Resume"):
        temp_path = Path("data") / uploaded.name
        temp_path.parent.mkdir(parents=True, exist_ok=True)
        temp_path.write_bytes(uploaded.getvalue())
        with st.spinner("Extracting skills & projects..."):
            parse_resume(str(temp_path), "resume.txt")
        if CACHE_PATH.exists():
            CACHE_PATH.unlink()
        st.success("Resume parsed! Cache cleared for re-scoring.")

    st.header("2. Scout Jobs")
    if st.button("Run / Refresh Scout"):
        with st.spinner("Fetching and scoring internships..."):
            run_pipeline()
        st.success("Done!")

cache = load_cache()
feedback = load_feedback()

if not cache:
    st.info("No cached results yet. Click **Run / Refresh Scout** in the sidebar to start.")
else:
    ranked = sorted(cache.values(), key=lambda x: x["match_score"], reverse=True)
    top_matches = [j for j in ranked if j["match_score"] >= MATCH_THRESHOLD]
    low_matches = [j for j in ranked if j["match_score"] < MATCH_THRESHOLD]

    def render_job(job: dict) -> None:
        url = job["url"]
        status = feedback.get(url, "Pending")
        with st.container(border=True):
            col1, col2 = st.columns([4, 1])
            with col1:
                st.subheader(f"[{job['match_score']}/10] {job['title']} — {job['company']}")
                st.caption(f"📍 {job['location']} | Status: **{status}** | [Apply Link]({url})")
                st.write(job["explanation"])
                if job["missing_skills"]:
                    st.write("**Skill Gaps:** " + ", ".join(job["missing_skills"]))
            with col2:
                if st.button("Apply", key=f"apply_{url}"):
                    feedback[url] = "Apply"
                    save_feedback(feedback)
                    st.rerun()
                if st.button("KIV", key=f"kiv_{url}"):
                    feedback[url] = "KIV"
                    save_feedback(feedback)
                    st.rerun()
                if st.button("Reject", key=f"reject_{url}"):
                    feedback[url] = "Reject"
                    save_feedback(feedback)
                    st.rerun()

    st.header(f"Top Matches ({len(top_matches)})")
    for job in top_matches:
        render_job(job)

    with st.expander(f"Low Matches / Skipped ({len(low_matches)})"):
        for job in low_matches:
            render_job(job)
