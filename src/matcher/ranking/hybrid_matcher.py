
import json
import math
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from matcher.taxonomy.normalizer import extract_skills


CONFIG_PATH = (
    Path(__file__).resolve().parents[3]
    / "config"
    / "matching_weights.json"
)


@lru_cache(maxsize=1)
def load_config() -> dict:
    with CONFIG_PATH.open(encoding="utf-8") as file:
        config = json.load(file)

    weights = config["weights"]

    required_keys = {
        "mandatory",
        "preferred",
        "text_similarity",
        "experience",
    }

    if set(weights) != required_keys:
        raise ValueError("Invalid scoring weight keys")

    if not all(0 <= value <= 1 for value in weights.values()):
        raise ValueError("Weights must be between 0 and 1")

    if not math.isclose(sum(weights.values()), 1.0):
        raise ValueError("Scoring weights must sum to 1.0")

    return config


def calculate_skill_coverage(
    candidate_skills: list[str],
    job_skills: list[str],
) -> dict:

    candidate_set = set(candidate_skills)
    job_set = set(job_skills)

    matched = candidate_set & job_set
    missing = job_set - candidate_set

    coverage = (
        len(matched) / len(job_set)
        if job_set
        else 1.0
    )

    return {
        "coverage": coverage,
        "matched_skills": sorted(matched),
        "missing_skills": sorted(missing),
    }


def calculate_text_similarity(
    resume_text: str,
    job_text: str,
) -> float:

    if not resume_text.strip() or not job_text.strip():
        return 0.0

    settings = load_config()["tfidf"]

    vectorizer = TfidfVectorizer(
        sublinear_tf=settings["sublinear_tf"],
        ngram_range=tuple(settings["ngram_range"]),
        stop_words=settings["stop_words"],
    )

    try:
        vectors = vectorizer.fit_transform(
            [resume_text, job_text]
        )
    except ValueError as error:
        if "empty vocabulary" in str(error):
            return 0.0
        raise

    similarity = cosine_similarity(
        vectors[0:1],
        vectors[1:2],
    )[0, 0]

    return float(max(0.0, min(1.0, similarity)))


def calculate_experience_alignment(
    candidate_years: float,
    required_years: float | None = None,
) -> float:

    if not math.isfinite(candidate_years) or candidate_years < 0:
        raise ValueError("Invalid candidate experience")

    if required_years is None:
        return 1.0

    if not math.isfinite(required_years) or required_years < 0:
        raise ValueError("Invalid required experience")

    if required_years == 0:
        return 1.0

    return min(candidate_years / required_years, 1.0)


def normalize_skill_list(skills: list[str]) -> list[str]:
    normalized = set()

    for skill in skills:
        result = extract_skills(skill)
        canonical = result["canonical_skills"]

        if canonical:
            normalized.update(canonical)
        elif skill.strip():
            normalized.add(skill.strip().casefold())

    return sorted(normalized)


def hybrid_match(
    candidate: dict,
    job: dict,
    similarity_fn: Callable[[str, str], float] | None = None,
) -> dict:

    # Use pairwise TF-IDF if no shared function is provided
    if similarity_fn is None:
        similarity_fn = calculate_text_similarity

    config = load_config()
    weights = config["weights"]
    guardrails = config["guardrails"]

    # 1. Normalize candidate and job skills
    resume_text = candidate.get("resume_text", "")

    candidate_skills = normalize_skill_list(
        candidate.get("raw_skills", [])
    )

    candidate_skills = sorted(
        set(candidate_skills)
        | set(extract_skills(resume_text)["canonical_skills"])
    )

    required_skills = normalize_skill_list(
        job.get("required_skills", [])
    )

    preferred_skills = normalize_skill_list(
        job.get("preferred_skills", [])
    )

    # 2. Calculate skill coverage
    mandatory = calculate_skill_coverage(
        candidate_skills, required_skills
    )

    preferred = calculate_skill_coverage(
        candidate_skills, preferred_skills
    )

    # 3. Construct job text
    job_text = " ".join([
        job.get("title", ""),
        job.get("description", ""),
        *required_skills,
        *preferred_skills,
    ])

    # 4. Calculate individual components
    components = {
        "mandatory": mandatory["coverage"],
        "preferred": preferred["coverage"],
        "text_similarity": similarity_fn(
            resume_text, job_text
        ),
        "experience": calculate_experience_alignment(
            candidate["years_exp"],
            job.get("required_years_exp"),
        ),
    }

    # 5. Calculate weighted contributions
    contributions = {
        key: value * weights[key] * 100
        for key, value in components.items()
    }

    raw_score = sum(contributions.values())

    # 6. Apply mandatory skill guardrail
    score = raw_score

    if components["mandatory"] < guardrails["mandatory_threshold"]:
        score = min(score, guardrails["maximum_score"])

    # 7. Return explainable result
    return {
        "candidate_id": candidate.get("candidate_id"),
        "job_id": job.get("job_id"),
        "score": round(score, 4),
        "raw_score": round(raw_score, 4),
        "guardrail_applied": score < raw_score,
        "matched_required_skills": mandatory["matched_skills"],
        "missing_required_skills": mandatory["missing_skills"],
        "matched_preferred_skills": preferred["matched_skills"],
        "missing_preferred_skills": preferred["missing_skills"],
        "components": {
            key: round(value * 100, 4)
            for key, value in components.items()
        },
        "weighted_contributions": {
            key: round(value, 4)
            for key, value in contributions.items()
        },
    }
