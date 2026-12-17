import json
import os
import time
from pathlib import Path
from dotenv import load_dotenv
from google import genai

from extract_skills import extract_job_skills
from match_jobs import match_job_to_resume

load_dotenv()

MATCH_THRESHOLD = 7


def run_evaluation(dataset_path: str = "eval_dataset.json") -> None:
    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
    resume_text = Path("resume.txt").read_text(encoding="utf-8")
    dataset = json.loads(Path(dataset_path).read_text(encoding="utf-8"))

    tp = fp = fn = tn = 0
    latencies = []

    for i, item in enumerate(dataset, start=1):
        start = time.perf_counter()
        extracted = extract_job_skills(client, item["title"], item["description"])
        match = match_job_to_resume(client, item["title"], extracted, resume_text)
        elapsed = time.perf_counter() - start
        latencies.append(elapsed)

        predicted = match.match_score >= MATCH_THRESHOLD
        expected = item["expected_match"]

        if predicted and expected:
            tp += 1
        elif predicted and not expected:
            fp += 1
        elif not predicted and expected:
            fn += 1
        else:
            tn += 1

        status = "PASS" if predicted == expected else "FAIL"
        print(
            f"[{status}] {item['title']} | score={match.match_score}/10 "
            f"| pred={predicted} exp={expected} | {elapsed:.2f}s"
        )

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    accuracy = (tp + tn) / len(dataset) if dataset else 0.0
    avg_latency = sum(latencies) / len(latencies) if latencies else 0.0

    print("\n--- Evaluation Summary ---")
    print(f"Samples:     {len(dataset)}")
    print(f"Accuracy:    {accuracy:.2%}")
    print(f"Precision:   {precision:.2%}")
    print(f"Recall:      {recall:.2%}")
    print(f"Avg Latency: {avg_latency:.2f}s / posting")


if __name__ == "__main__":
    run_evaluation()
