
from matcher.ranking.hybrid_matcher import normalize_skill_list
from matcher.taxonomy.normalizer import extract_skills


def keyword_match(candidate: dict, job: dict) -> dict:

    # 1. Normalize candidate skills
    candidate_skills = set(
        normalize_skill_list(
            candidate.get("raw_skills", [])
        )
    )

    candidate_skills.update(
        extract_skills(
            candidate.get("resume_text", "")
        )["canonical_skills"]
    )

    # 2. Combine required and preferred skills
    job_skills = set(
        normalize_skill_list(
            job.get("required_skills", [])
            + job.get("preferred_skills", [])
        )
    )

    # 3. Find matched and missing skills
    matched = candidate_skills & job_skills
    missing = job_skills - candidate_skills

    # 4. Calculate keyword score
    score = (
        len(matched) / len(job_skills) * 100
        if job_skills
        else 100.0
    )

    # 5. Return result
    return {
        "candidate_id": candidate.get("candidate_id"),
        "job_id": job.get("job_id"),
        "score": round(score, 4),
        "matched_skills": sorted(matched),
        "missing_skills": sorted(missing),
    }
