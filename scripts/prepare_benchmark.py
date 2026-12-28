
import json
import random
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

SEED = 42

BENCHMARK_JOBS = {
    "AI/ML": "J0009",
    "Python Backend": "J0007",
    "Frontend": "J0011",
    "Data Analytics": "J0005",
}

OUTPUT_PATH = ROOT / "eval/annotation_draft.jsonl"


def load_jsonl(path):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def main():
    candidates = load_jsonl(
        ROOT / "data/synthetic/candidates.jsonl"
    )

    jobs = load_jsonl(
        ROOT / "data/synthetic/jobs.jsonl"
    )

    job_lookup = {
        job["job_id"]: job for job in jobs
    }

    rng = random.Random(SEED)

    records = []

    for domain, job_id in BENCHMARK_JOBS.items():

        job = job_lookup[job_id]

        same_role = [
            candidate for candidate in candidates
            if job["title"] in candidate["resume_text"]
        ]

        other_roles = [
            candidate for candidate in candidates
            if job["title"] not in candidate["resume_text"]
        ]

        selected = (
            rng.sample(same_role, 15)
            + rng.sample(other_roles, 15)
        )

        for candidate in selected:

            records.append({
                "candidate_id": candidate["candidate_id"],
                "job_id": job_id,
                "domain": domain,
                "job_title": job["title"],
                "required_skills": job["required_skills"],
                "preferred_skills": job["preferred_skills"],
                "resume_text": candidate["resume_text"],
                "candidate_skills": candidate["raw_skills"],
                "years_exp": candidate["years_exp"],
                "relevance": None,
                "rationale": "",
            })

        print(f"{domain}: {len(selected)} pairs")

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT_PATH.open(
        "w", encoding="utf-8"
    ) as file:

        for record in records:
            file.write(
                json.dumps(record, ensure_ascii=False)
                + "\n"
            )

    print(f"\nTotal pairs: {len(records)}")
    print(f"Saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
