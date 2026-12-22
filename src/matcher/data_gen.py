
"""Generate deterministic synthetic recruitment datasets."""

import argparse
import json
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path


SEED = 42
NUM_CANDIDATES = 300
NUM_JOBS = 60
NUM_APPLICATIONS = 1200

START_DATE = datetime(2026, 1, 1, tzinfo=timezone.utc)
END_DATE = datetime(2026, 7, 1, tzinfo=timezone.utc)

CITIES = [
    "Karachi",
    "Lahore",
    "Islamabad",
    "Sukkur",
    "Hyderabad",
    "Rawalpindi",
    "Multan",
    "Peshawar",
]

SKILL_ALIASES = {
    "Python": ["Python", "python ", "PYTHON", "python"],
    "SQL": ["SQL", "sql", "Sql "],
    "Machine Learning": ["Machine Learning", "ML", "machine learning"],
    "Deep Learning": ["Deep Learning", "DL", "deep learning"],
    "Pandas": ["Pandas", "pandas", "PANDAS"],
    "NumPy": ["NumPy", "numpy", "Numpy"],
    "Scikit-learn": ["Scikit-learn", "sklearn", "scikit learn"],
    "TensorFlow": ["TensorFlow", "tensorflow", "TF"],
    "PyTorch": ["PyTorch", "pytorch", "PYTORCH"],
    "FastAPI": ["FastAPI", "fastapi", "Fast API"],
    "JavaScript": ["JavaScript", "JS", "javascript"],
    "Node.js": ["Node.js", "NodeJS", "node js"],
    "React": ["React", "ReactJS", "react.js"],
    "PostgreSQL": ["PostgreSQL", "postgres", "postgresql"],
    "Docker": ["Docker", "docker", "DOCKER"],
    "Git": ["Git", "git", "GIT"],
    "AWS": ["AWS", "aws", "Amazon Web Services"],
    "Excel": ["Excel", "MS Excel", "excel"],
    "Power BI": ["Power BI", "PowerBI", "power bi"],
    "NLP": ["NLP", "nlp", "Natural Language Processing"],
    "REST API": ["REST API", "REST", "rest api"],
    "Linux": ["Linux", "linux", "LINUX"],
    "Statistics": ["Statistics", "statistics", "Stats"],
    "Data Visualization": ["Data Visualization", "data viz"],
}

JOB_PROFILES = {
    "Data Scientist": {
        "required": ["Python", "SQL", "Machine Learning", "Statistics"],
        "preferred": ["Pandas", "Scikit-learn", "Data Visualization"],
    },
    "Machine Learning Engineer": {
        "required": ["Python", "Machine Learning", "Scikit-learn"],
        "preferred": ["Docker", "FastAPI", "PyTorch"],
    },
    "Backend Developer": {
        "required": ["Python", "FastAPI", "SQL", "REST API"],
        "preferred": ["Docker", "PostgreSQL", "Git"],
    },
    "Frontend Developer": {
        "required": ["JavaScript", "React", "Git"],
        "preferred": ["Node.js", "REST API"],
    },
    "Data Analyst": {
        "required": ["SQL", "Excel", "Statistics"],
        "preferred": ["Python", "Power BI", "Data Visualization"],
    },
    "AI Engineer": {
        "required": ["Python", "Deep Learning", "NLP"],
        "preferred": ["PyTorch", "TensorFlow", "FastAPI"],
    },
    "DevOps Engineer": {
        "required": ["Linux", "Docker", "Git"],
        "preferred": ["AWS", "Python"],
    },
    "Full Stack Developer": {
        "required": ["JavaScript", "React", "Node.js", "SQL"],
        "preferred": ["Docker", "PostgreSQL", "REST API"],
    },
}


def random_timestamp(rng, start, end):
    """Return a deterministic timestamp within the given interval."""
    seconds = int((end - start).total_seconds())
    offset = rng.randrange(seconds)
    return (start + timedelta(seconds=offset)).isoformat()


def generate_dataset(seed=SEED):
    """Return candidates, jobs and applications using a fixed seed."""
    rng = random.Random(seed)

    candidates = []
    jobs = []
    applications = []

    candidate_skills = {}
    job_lookup = {}

    titles = list(JOB_PROFILES)
    all_skills = list(SKILL_ALIASES)

    # Generate candidate profiles.
    for i in range(1, NUM_CANDIDATES + 1):
        candidate_id = f"C{i:04d}"
        city = rng.choice(CITIES)

        is_fresh_grad = rng.random() < 0.25

        if is_fresh_grad:
            years_exp = 0
            skill_count = rng.randint(1, 3)
        else:
            years_exp = rng.randint(1, 15)
            skill_count = rng.randint(4, 10)

        target_role = rng.choice(titles)
        profile = JOB_PROFILES[target_role]

        role_skills = profile["required"] + profile["preferred"]

        selected_skills = rng.sample(
            role_skills,
            min(skill_count, len(role_skills)),
        )

        remaining_skills = [
            skill for skill in all_skills
            if skill not in selected_skills
        ]

        selected_skills += rng.sample(
            remaining_skills,
            skill_count - len(selected_skills),
        )

        raw_skills = [
            rng.choice(SKILL_ALIASES[skill])
            for skill in selected_skills
        ]

        if is_fresh_grad:
            resume_text = (
                f"Recent graduate based in {city}. "
                f"Interested in {target_role} roles. "
                f"Skills: {', '.join(raw_skills)}. "
                "Completed academic and personal projects."
            )
        else:
            resume_text = (
                f"Professional based in {city} with "
                f"{years_exp} years of experience. "
                f"Background in {target_role} work. "
                f"Skills: {', '.join(raw_skills)}."
            )

        candidates.append({
            "candidate_id": candidate_id,
            "city": city,
            "years_exp": years_exp,
            "raw_skills": raw_skills,
            "resume_text": resume_text,
        })

        candidate_skills[candidate_id] = selected_skills

    # Generate job postings.
    for i in range(1, NUM_JOBS + 1):
        job_id = f"J{i:04d}"
        title = rng.choice(titles)
        profile = JOB_PROFILES[title]

        created_at = random_timestamp(
            rng,
            START_DATE,
            END_DATE - timedelta(days=7),
        )

        job = {
            "job_id": job_id,
            "title": title,
            "required_skills": list(profile["required"]),
            "preferred_skills": list(profile["preferred"]),
            "created_at": created_at,
        }

        jobs.append(job)
        job_lookup[job_id] = job

    # Generate unique candidate-job application pairs.
    all_pairs = [
        (candidate["candidate_id"], job["job_id"])
        for candidate in candidates
        for job in jobs
    ]

    selected_pairs = rng.sample(all_pairs, NUM_APPLICATIONS)

    # Generate application outcomes.
    for candidate_id, job_id in selected_pairs:
        job = job_lookup[job_id]

        skills = set(candidate_skills[candidate_id])
        required = set(job["required_skills"])
        preferred = set(job["preferred_skills"])

        required_match = len(skills & required) / len(required)
        preferred_match = len(skills & preferred) / len(preferred)

        probability = (
            0.05
            + 0.70 * required_match
            + 0.20 * preferred_match
        )

        shortlisted = int(rng.random() < probability)

        applied_at = random_timestamp(
            rng,
            datetime.fromisoformat(job["created_at"]),
            END_DATE,
        )

        applications.append({
            "candidate_id": candidate_id,
            "job_id": job_id,
            "applied_at": applied_at,
            "shortlisted": shortlisted,
        })

    return {
        "candidates": candidates,
        "jobs": jobs,
        "applications": applications,
    }


def write_dataset(dataset, output_dir):
    """Write deterministic UTF-8 JSONL files."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for name, records in dataset.items():
        file_path = output_dir / f"{name}.jsonl"

        with file_path.open(
            "w", encoding="utf-8", newline="\n"
        ) as file:
            for record in records:
                line = json.dumps(
                    record,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                )
                file.write(line + "\n")

        print(f"Generated {len(records)} records: {file_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Generate synthetic recruitment datasets."
    )

    parser.add_argument("--seed", type=int, default=SEED)

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/synthetic"),
    )

    args = parser.parse_args()

    dataset = generate_dataset(seed=args.seed)
    write_dataset(dataset, args.output_dir)


if __name__ == "__main__":
    main()
