
import pytest

from matcher.ranking.text_similarity import TextSimilarity
from matcher.ranking.hybrid_matcher import hybrid_match


@pytest.fixture
def similarity_model():

    return TextSimilarity().fit([
        "Python FastAPI SQL",
        "React JavaScript CSS",
        "Docker Linux Git",
    ])


def test_identical_text(similarity_model):

    score = similarity_model.similarity(
        "Python FastAPI",
        "Python FastAPI",
    )

    assert score == pytest.approx(1.0)


def test_unrelated_text(similarity_model):

    score = similarity_model.similarity(
        "Python",
        "React",
    )

    assert score == 0.0


def test_partial_similarity(similarity_model):

    score = similarity_model.similarity(
        "Python FastAPI",
        "Python SQL",
    )

    assert 0 < score < 1


def test_empty_text(similarity_model):

    assert similarity_model.similarity(
        "", "Python"
    ) == 0.0


def test_unfitted_vectorizer():

    model = TextSimilarity()

    with pytest.raises(RuntimeError):
        model.similarity("Python", "SQL")


def test_injected_similarity_function():

    candidate = {
        "resume_text": "Python",
        "raw_skills": ["Python"],
        "years_exp": 2,
    }

    job = {
        "title": "Python Developer",
        "required_skills": ["Python"],
        "preferred_skills": ["Docker"],
    }

    result = hybrid_match(
        candidate,
        job,
        similarity_fn=lambda *_: 0.8,
    )

    assert result["components"]["text_similarity"] == 80.0

    assert result["weighted_contributions"][
        "text_similarity"
    ] == pytest.approx(12.0)

    assert result["score"] == pytest.approx(77.0)
