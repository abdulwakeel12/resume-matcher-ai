
import pytest

from matcher.ranking import hybrid_matcher


# Test 1: Mandatory skill guardrail
def test_mandatory_skill_guardrail(monkeypatch):

    monkeypatch.setattr(
        hybrid_matcher,
        "calculate_text_similarity",
        lambda *_: 1.0,
    )

    candidate = {
        "candidate_id": "C001",
        "resume_text": "Python Docker",
        "raw_skills": ["Python", "Docker"],
        "years_exp": 5,
    }

    job = {
        "job_id": "J001",
        "title": "Backend Developer",
        "required_skills": [
            "Python", "Docker", "Git", "Linux", "SQL"
        ],
        "preferred_skills": ["Python"],
        "required_years_exp": 3,
    }

    result = hybrid_matcher.hybrid_match(candidate, job)

    assert result["components"]["mandatory"] == 40.0
    assert result["raw_score"] == pytest.approx(67.0)
    assert result["score"] == 55.0
    assert result["guardrail_applied"] is True


# Test 2: Exact 50% guardrail threshold
def test_guardrail_exact_threshold(monkeypatch):

    monkeypatch.setattr(
        hybrid_matcher,
        "calculate_text_similarity",
        lambda *_: 1.0,
    )

    candidate = {
        "resume_text": "Python Docker",
        "raw_skills": ["Python", "Docker"],
        "years_exp": 5,
    }

    job = {
        "title": "Backend Developer",
        "required_skills": [
            "Python", "Docker", "Git", "Linux"
        ],
        "preferred_skills": ["Python"],
        "required_years_exp": 3,
    }

    result = hybrid_matcher.hybrid_match(candidate, job)

    assert result["components"]["mandatory"] == 50.0
    assert result["score"] == pytest.approx(72.5)
    assert result["guardrail_applied"] is False


# Tests 3-5: Component score bounds
@pytest.mark.parametrize(
    "candidate_skills",
    [
        [],
        ["Python"],
        ["Python", "Docker", "Git"],
    ],
)
def test_component_score_bounds(candidate_skills):

    candidate = {
        "resume_text": " ".join(candidate_skills),
        "raw_skills": candidate_skills,
        "years_exp": 2,
    }

    job = {
        "title": "Backend Developer",
        "required_skills": ["Python", "Docker", "Git"],
        "preferred_skills": ["Python"],
        "required_years_exp": 3,
    }

    result = hybrid_matcher.hybrid_match(candidate, job)

    assert 0 <= result["score"] <= 100
    assert 0 <= result["raw_score"] <= 100

    assert set(result["components"]) == {
        "mandatory",
        "preferred",
        "text_similarity",
        "experience",
    }

    for value in result["components"].values():
        assert 0 <= value <= 100


# Test 6: Explainable skill attribution
def test_explainable_skill_attribution():

    candidate = {
        "resume_text": "Python and ReactJS",
        "raw_skills": ["Python", "ReactJS"],
        "years_exp": 2,
    }

    job = {
        "title": "Full Stack Developer",
        "required_skills": ["Python", "React.js", "Docker"],
        "preferred_skills": ["Git"],
    }

    result = hybrid_matcher.hybrid_match(candidate, job)

    assert result["matched_required_skills"] == [
        "python", "react"
    ]

    assert result["missing_required_skills"] == ["docker"]
    assert result["missing_preferred_skills"] == ["git"]
