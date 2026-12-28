
import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from matcher.ranking.hybrid_matcher import (
    hybrid_match,
    normalize_skill_list,
)
from matcher.ranking.keyword_matcher import keyword_match
from matcher.ranking.metrics import (
    precision_at_k,
    ndcg_at_k,
)
from matcher.ranking.text_similarity import TextSimilarity


ROOT = Path(__file__).resolve().parents[1]


def load_jsonl(path: Path) -> list[dict]:

    with path.open(encoding="utf-8") as file:
        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


def build_job_text(job: dict) -> str:

    return " ".join([
        job.get("title", ""),
        job.get("description", ""),
        *normalize_skill_list(
            job.get("required_skills", [])
        ),
        *normalize_skill_list(
            job.get("preferred_skills", [])
        ),
    ])


def evaluate(
    records: list[dict],
    candidates: dict,
    jobs: dict,
    matcher,
) -> dict:

    groups = defaultdict(list)

    # 1. Score every candidate-job pair
    for record in records:

        candidate = candidates[record["candidate_id"]]
        job = jobs[record["job_id"]]

        result = matcher(candidate, job)

        groups[record["job_id"]].append({
            "candidate_id": record["candidate_id"],
            "score": result["score"],
            "relevance": record["relevance"],
        })

    results = []

    # 2. Rank candidates separately for each job
    for job_id, rows in sorted(groups.items()):

        ranked = sorted(
            rows,
            key=lambda row: (
                -row["score"],
                row["candidate_id"],
            ),
        )

        relevance = [
            row["relevance"]
            for row in ranked
        ]

        # 3. Calculate ranking metrics
        results.append({
            "job_id": job_id,
            "precision_at_5": precision_at_k(relevance),
            "ndcg_at_10": ndcg_at_k(relevance),
        })

    # 4. Average metrics across jobs
    return {
        "precision_at_5": mean(
            row["precision_at_5"]
            for row in results
        ),
        "ndcg_at_10": mean(
            row["ndcg_at_10"]
            for row in results
        ),
        "per_job": results,
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--split",
        choices=["dev", "holdout"],
        default="dev",
    )

    args = parser.parse_args()

    # Load benchmark and synthetic data
    benchmark = load_jsonl(
        ROOT / "eval/golden_v1.jsonl"
    )

    candidate_rows = load_jsonl(
        ROOT / "data/synthetic/candidates.jsonl"
    )

    job_rows = load_jsonl(
        ROOT / "data/synthetic/jobs.jsonl"
    )

    candidates = {
        row["candidate_id"]: row
        for row in candidate_rows
    }

    jobs = {
        row["job_id"]: row
        for row in job_rows
    }

    # Fit shared TF-IDF using the job corpus
    corpus = [
        build_job_text(job)
        for job in job_rows
    ]

    similarity_model = TextSimilarity().fit(corpus)

    # Select the requested evaluation split
    records = [
        row for row in benchmark
        if row["split"] == args.split
    ]

    # Evaluate keyword baseline
    baseline = evaluate(
        records,
        candidates,
        jobs,
        keyword_match,
    )

    # Evaluate hybrid matcher
    hybrid = evaluate(
        records,
        candidates,
        jobs,
        lambda candidate, job: hybrid_match(
            candidate,
            job,
            similarity_fn=similarity_model.similarity,
        ),
    )

    print(f"\nEvaluation split: {args.split}")
    print(f"Candidate-job pairs: {len(records)}")

    print("\nModel Comparison")
    print("-" * 55)

    print(
        f"{'Model':<20}"
        f"{'Precision@5':>15}"
        f"{'NDCG@10':>15}"
    )

    for name, result in [
        ("Keyword baseline", baseline),
        ("Hybrid matcher", hybrid),
    ]:
        print(
            f"{name:<20}"
            f"{result['precision_at_5']:>15.4f}"
            f"{result['ndcg_at_10']:>15.4f}"
        )

    print("\nHybrid improvement")

    print(
        "Precision@5:",
        round(
            hybrid["precision_at_5"]
            - baseline["precision_at_5"],
            4,
        ),
    )

    print(
        "NDCG@10:",
        round(
            hybrid["ndcg_at_10"]
            - baseline["ndcg_at_10"],
            4,
        ),
    )

    print("\nPer-job results")

    for name, result in [
        ("Keyword baseline", baseline),
        ("Hybrid matcher", hybrid),
    ]:

        print(f"\n{name}")

        for row in result["per_job"]:
            print(
                row["job_id"],
                jobs[row["job_id"]]["title"],
                f"P@5={row['precision_at_5']:.4f}",
                f"NDCG@10={row['ndcg_at_10']:.4f}",
            )


if __name__ == "__main__":
    main()
