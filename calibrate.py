import json
import os
from pathlib import Path
from dotenv import load_dotenv
from google import genai

from extract_skills import extract_job_skills
from llm_utils import compute_hybrid_score, cosine_similarity, get_embedding
from match_jobs import match_job_to_resume

load_dotenv()

MATCH_THRESHOLD = 7.0


def f1_score(precision: float, recall: float) -> float:
    if precision + recall == 0:
        return 0.0
    return 2 * (precision * recall) / (precision + recall)


def calibrate(dataset_path: str = "eval_dataset.json") -> None:
    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
    resume_text = Path("resume.txt").read_text(encoding="utf-8")
    dataset = json.loads(Path(dataset_path).read_text(encoding="utf-8"))

    print(f"Collecting signals for {len(dataset)} eval sample(s)...")
    resume_emb = get_embedding(client, resume_text)
    samples = []
    for item in dataset:
        extracted = extract_job_skills(client, item["title"], item["description"])
        match = match_job_to_resume(client, item["title"], extracted, resume_text)
        job_emb = get_embedding(client, f"{item['title']}\n{item['description']}")
        sim = cosine_similarity(resume_emb, job_emb)
        samples.append({
            "llm_score": match.match_score,
            "sim": sim,
            "required_skills": extracted.required_skills,
            "expected": item["expected_match"],
        })

    best = None
    for i in range(0, 11):
        for j in range(0, 11 - i):
            k = 10 - i - j
            weights = (i / 10, j / 10, k / 10)
            tp = fp = fn = tn = 0
            for s in samples:
                score = compute_hybrid_score(
                    s["llm_score"], s["sim"], resume_text, s["required_skills"], weights
                )
                pred = score >= MATCH_THRESHOLD
                exp = s["expected"]
                if pred and exp:
                    tp += 1
                elif pred and not exp:
                    fp += 1
                elif not pred and exp:
                    fn += 1
                else:
                    tn += 1

            prec = tp / (tp + fp) if (tp + fp) else 0.0
            rec = tp / (tp + fn) if (tp + fn) else 0.0
            f1 = f1_score(prec, rec)
            acc = (tp + tn) / len(samples) if samples else 0.0

            if best is None or f1 > best["f1"]:
                best = {"weights": weights, "f1": f1, "precision": prec, "recall": rec, "accuracy": acc}

    print("\n--- Best Hybrid Weights ---")
    print(f"Weights (LLM, Sim, Overlap): {best['weights']}")
    print(f"F1:        {best['f1']:.2%}")
    print(f"Precision: {best['precision']:.2%}")
    print(f"Recall:    {best['recall']:.2%}")
    print(f"Accuracy:  {best['accuracy']:.2%}")


if __name__ == "__main__":
    calibrate()
