import json
from pathlib import Path

from evaluate import run_evaluation

FEEDBACK_PATH = Path("data/feedback.json")
RESULTS_PATH = Path("data/results.json")
EVAL_PATH = Path("eval_dataset.json")


def build_eval_from_feedback() -> int:
    if not FEEDBACK_PATH.exists() or not RESULTS_PATH.exists():
        print("Need both data/feedback.json and data/results.json. Use the UI to Apply/Reject jobs first.")
        return 0

    feedback = json.loads(FEEDBACK_PATH.read_text(encoding="utf-8"))
    results = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))

    dataset = []
    for url, status in feedback.items():
        if status not in {"Apply", "Reject"} or url not in results:
            continue
        job = results[url]
        dataset.append(
            {
                "title": job["title"],
                "description": f"{job.get('explanation', '')} Missing: {', '.join(job.get('missing_skills', []))}",
                "expected_match": status == "Apply",
            }
        )

    if not dataset:
        print("No Apply/Reject feedback found yet.")
        return 0

    EVAL_PATH.write_text(json.dumps(dataset, indent=2), encoding="utf-8")
    print(f"Generated {len(dataset)} labeled sample(s) in {EVAL_PATH}.\n")
    return len(dataset)


if __name__ == "__main__":
    if build_eval_from_feedback() > 0:
        run_evaluation(str(EVAL_PATH))
