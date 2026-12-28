
import json
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def load_jsonl(path):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def main():

    records = load_jsonl(
        ROOT / "eval/golden_v1.jsonl"
    )

    candidates = load_jsonl(
        ROOT / "data/synthetic/candidates.jsonl"
    )

    jobs = load_jsonl(
        ROOT / "data/synthetic/jobs.jsonl"
    )

    candidate_ids = {
        c["candidate_id"] for c in candidates
    }

    job_ids = {
        j["job_id"] for j in jobs
    }

    # 1. Validate total records
    assert len(records) == 120

    # 2. Validate unique pairs
    pairs = {
        (r["candidate_id"], r["job_id"])
        for r in records
    }

    assert len(pairs) == len(records)

    # 3. Validate individual records
    for record in records:

        assert record["candidate_id"] in candidate_ids
        assert record["job_id"] in job_ids

        assert type(record["relevance"]) is int
        assert record["relevance"] in {0, 1, 2, 3}

        assert record["split"] in {"dev", "holdout"}
        assert record["rationale"].strip()

    # 4. Validate distributions
    domains = Counter(r["domain"] for r in records)
    splits = Counter(r["split"] for r in records)
    labels = Counter(r["relevance"] for r in records)

    assert domains == {
        "AI/ML": 30,
        "Python Backend": 30,
        "Frontend": 30,
        "Data Analytics": 30,
    }

    assert splits == {
        "dev": 70,
        "holdout": 50,
    }

    # 5. Ensure enough candidates per ranking group
    groups = Counter(
        (r["job_id"], r["split"])
        for r in records
    )

    assert len(groups) == 8
    assert all(count >= 10 for count in groups.values())

    print("Total records:", len(records))
    print("Unique pairs:", len(pairs))
    print("Domains:", dict(domains))
    print("Splits:", dict(splits))
    print("Relevance labels:", dict(sorted(labels.items())))
    print("Ranking groups:", dict(groups))

    print("\nAll benchmark validation checks passed.")


if __name__ == "__main__":
    main()
