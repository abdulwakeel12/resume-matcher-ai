
"""Tests for deterministic synthetic recruitment datasets."""

import json
from datetime import datetime

import pytest

from matcher.data_gen import (
    START_DATE,
    END_DATE,
    generate_dataset,
    write_dataset,
)


@pytest.fixture(scope="module")
def dataset():
    """Generate a shared synthetic dataset for validation."""
    return generate_dataset(seed=42)


def test_deterministic_reproducibility():
    """The same seed must produce identical datasets."""
    run1 = generate_dataset(seed=42)
    run2 = generate_dataset(seed=42)

    assert run1 == run2


def test_different_seeds():
    """Different seeds should produce different datasets."""
    run1 = generate_dataset(seed=42)
    run2 = generate_dataset(seed=43)

    assert run1 != run2


def test_record_counts(dataset):
    """Verify all required dataset sizes."""
    assert len(dataset["candidates"]) == 300
    assert len(dataset["jobs"]) == 60
    assert len(dataset["applications"]) == 1200


def test_candidate_schema(dataset):
    """Validate candidate fields and data types."""
    expected_fields = {
        "candidate_id",
        "city",
        "years_exp",
        "raw_skills",
        "resume_text",
    }

    for candidate in dataset["candidates"]:
        assert set(candidate) == expected_fields
        assert isinstance(candidate["candidate_id"], str)
        assert isinstance(candidate["city"], str)
        assert isinstance(candidate["years_exp"], int)
        assert 0 <= candidate["years_exp"] <= 15
        assert isinstance(candidate["raw_skills"], list)
        assert candidate["raw_skills"]
        assert all(
            isinstance(skill, str)
            for skill in candidate["raw_skills"]
        )
        assert isinstance(candidate["resume_text"], str)
        assert candidate["resume_text"]


def test_job_schema(dataset):
    """Validate job posting fields and data types."""
    expected_fields = {
        "job_id",
        "title",
        "required_skills",
        "preferred_skills",
        "created_at",
    }

    for job in dataset["jobs"]:
        assert set(job) == expected_fields
        assert isinstance(job["job_id"], str)
        assert isinstance(job["title"], str)
        assert isinstance(job["required_skills"], list)
        assert isinstance(job["preferred_skills"], list)
        assert job["required_skills"]
        assert job["preferred_skills"]

        assert not (
            set(job["required_skills"])
            & set(job["preferred_skills"])
        )


def test_application_schema(dataset):
    """Validate application fields and binary outcomes."""
    expected_fields = {
        "candidate_id",
        "job_id",
        "applied_at",
        "shortlisted",
    }

    for application in dataset["applications"]:
        assert set(application) == expected_fields
        assert isinstance(application["candidate_id"], str)
        assert isinstance(application["job_id"], str)
        assert type(application["shortlisted"]) is int
        assert application["shortlisted"] in (0, 1)


def test_unique_ids(dataset):
    """Candidate and job identifiers must be unique."""
    candidate_ids = [
        candidate["candidate_id"]
        for candidate in dataset["candidates"]
    ]

    job_ids = [
        job["job_id"]
        for job in dataset["jobs"]
    ]

    assert len(candidate_ids) == len(set(candidate_ids))
    assert len(job_ids) == len(set(job_ids))


def test_referential_integrity(dataset):
    """Applications must reference existing candidates and jobs."""
    candidate_ids = {
        candidate["candidate_id"]
        for candidate in dataset["candidates"]
    }

    job_ids = {
        job["job_id"]
        for job in dataset["jobs"]
    }

    for application in dataset["applications"]:
        assert application["candidate_id"] in candidate_ids
        assert application["job_id"] in job_ids


def test_no_duplicate_applications(dataset):
    """Candidate-job application pairs must be unique."""
    pairs = [
        (application["candidate_id"], application["job_id"])
        for application in dataset["applications"]
    ]

    assert len(pairs) == len(set(pairs))


def test_timestamp_range(dataset):
    """Timestamps must fall within the six-month window."""
    months = set()

    for job in dataset["jobs"]:
        created_at = datetime.fromisoformat(job["created_at"])

        assert created_at.tzinfo is not None
        assert START_DATE <= created_at < END_DATE

    for application in dataset["applications"]:
        applied_at = datetime.fromisoformat(
            application["applied_at"]
        )

        assert applied_at.tzinfo is not None
        assert START_DATE <= applied_at < END_DATE

        months.add(applied_at.month)

    assert months == {1, 2, 3, 4, 5, 6}


def test_application_chronology(dataset):
    """Applications cannot precede job creation."""
    job_dates = {
        job["job_id"]: datetime.fromisoformat(job["created_at"])
        for job in dataset["jobs"]
    }

    for application in dataset["applications"]:
        applied_at = datetime.fromisoformat(
            application["applied_at"]
        )

        assert applied_at >= job_dates[application["job_id"]]


def test_fresh_graduate_profiles(dataset):
    """Verify fresh graduates and sparse skill profiles."""
    fresh_graduates = [
        candidate
        for candidate in dataset["candidates"]
        if candidate["years_exp"] == 0
    ]

    assert fresh_graduates

    assert all(
        1 <= len(candidate["raw_skills"]) <= 3
        for candidate in fresh_graduates
    )

    assert any(
        candidate["years_exp"] > 0
        for candidate in dataset["candidates"]
    )


def test_messy_skill_strings(dataset):
    """Verify realistic skill aliases and inconsistent casing."""
    skills = {
        skill
        for candidate in dataset["candidates"]
        for skill in candidate["raw_skills"]
    }

    assert "Python" in skills
    assert "python " in skills
    assert "Node.js" in skills
    assert "NodeJS" in skills

    assert any(skill != skill.strip() for skill in skills)
    assert any(skill.islower() for skill in skills)
    assert any(skill.isupper() for skill in skills)


def test_outcome_diversity(dataset):
    """Both shortlisted and rejected applications must exist."""
    outcomes = {
        application["shortlisted"]
        for application in dataset["applications"]
    }

    assert outcomes == {0, 1}


def test_byte_identical_outputs(tmp_path):
    """Independent runs must produce byte-identical JSONL files."""
    run1_dir = tmp_path / "run1"
    run2_dir = tmp_path / "run2"

    write_dataset(generate_dataset(seed=42), run1_dir)
    write_dataset(generate_dataset(seed=42), run2_dir)

    for filename in (
        "candidates.jsonl",
        "jobs.jsonl",
        "applications.jsonl",
    ):
        first = (run1_dir / filename).read_bytes()
        second = (run2_dir / filename).read_bytes()

        assert first == second
        assert b"\r\n" not in first
        assert first.endswith(b"\n")


def test_jsonl_round_trip(dataset, tmp_path):
    """Written JSONL files must preserve the original records."""
    write_dataset(dataset, tmp_path)

    for name, expected_records in dataset.items():
        file_path = tmp_path / f"{name}.jsonl"

        with file_path.open(encoding="utf-8") as file:
            actual_records = [
                json.loads(line)
                for line in file
            ]

        assert actual_records == expected_records
