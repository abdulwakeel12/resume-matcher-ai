
import pytest

from matcher.taxonomy.normalizer import (
    extract_skills,
    load_taxonomy,
)


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Python3", ["python"]),
        ("Node.js", ["nodejs"]),
        ("C++", ["cpp"]),
        ("C#", ["csharp"]),
        (".NET", ["dotnet"]),
        ("sklearn", ["scikit-learn"]),
        ("Vue 3", ["vue"]),
        ("React.js", ["react"]),
        ("Google Analytics and good teamwork", []),
        ("React", ["react"]),
        ("chair and daily activities", []),
        ("accounting and communication", []),
        ("Python Python Python", ["python"]),
        ("Python, python3, py", ["python"]),
        ("", []),
        ("   ", []),
        ("Experienced in Python.", ["python"]),
        ("C++, C#, .NET", ["cpp", "csharp", "dotnet"]),
        ("Docker, Kubernetes, AWS", ["aws", "docker", "kubernetes"]),
        ("Go, R, C, AI", ["ai", "c", "go", "r"]),
        ("PYTHON, SKLEARN", ["python", "scikit-learn"]),
        ("NodeJS and Vue3", ["nodejs", "vue"]),
    ],
)
def test_extract_skills(text: str, expected: list[str]):
    result = extract_skills(text)
    assert result["canonical_skills"] == expected


def test_raw_alias_preservation():
    result = extract_skills("Python3 and sklearn")
    assert result["matched_aliases"] == ["Python3", "sklearn"]


def test_duplicate_aliases():
    result = extract_skills("Python Python Python")
    assert result["matched_aliases"] == ["Python"]


def test_invalid_input():
    with pytest.raises(TypeError):
        extract_skills(None)


def test_taxonomy_requirements():
    taxonomy = load_taxonomy()
    assert len(taxonomy) >= 60
    assert sum(map(len, taxonomy.values())) >= 80


def test_empty_output_structure():
    assert extract_skills("") == {
        "canonical_skills": [],
        "matched_aliases": [],
    }
