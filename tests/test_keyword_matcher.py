
import pytest

from matcher.ranking.keyword_matcher import keyword_match


@pytest.mark.parametrize(
    "skills, expected_score",
    [
        (["Python", "SQL", "Docker"], 100.0),
        (["Python", "SQL"], 66.6667),
        (["Python"], 33.3333),
        ([], 0.0),
    ],
)
def test_keyword_score(skills, expected_score):

    candidate = {
        "raw_skills": skills,
    }

    job = {
        "required_skills": ["Python", "SQL"],
        "preferred_skills": ["Docker"],
    }

    result = keyword_match(candidate, job)

    assert result["score"] == pytest.approx(
        expected_score
    )


def test_keyword_skill_normalization():

    candidate = {
        "raw_skills": ["ReactJS", "PYTHON"],
    }

    job = {
        "required_skills": ["React.js", "Python"],
    }

    result = keyword_match(candidate, job)

    assert result["score"] == 100.0
    assert result["matched_skills"] == [
        "python", "react"
    ]


def test_empty_job_skills():

    candidate = {
        "raw_skills": ["Python"],
    }

    job = {
        "required_skills": [],
        "preferred_skills": [],
    }

    result = keyword_match(candidate, job)

    assert result["score"] == 100.0
