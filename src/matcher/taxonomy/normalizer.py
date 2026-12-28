
import json
import re
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel


TAXONOMY_PATH = (
    Path(__file__).resolve().parents[3]
    / "data"
    / "taxonomy.json"
)


class SkillExtractionResult(BaseModel):
    canonical_skills: list[str]
    matched_aliases: list[str]


@lru_cache(maxsize=1)
def load_taxonomy() -> dict[str, list[str]]:
    with TAXONOMY_PATH.open(encoding="utf-8") as file:
        return json.load(file)


@lru_cache(maxsize=1)
def compile_patterns() -> dict[str, re.Pattern[str]]:
    patterns = {}

    for canonical, aliases in load_taxonomy().items():
        escaped = [
            re.escape(alias)
            for alias in sorted(aliases, key=len, reverse=True)
        ]

        pattern = (
            r"(?<![A-Za-z0-9_+#.])"
            + "(?:" + "|".join(escaped) + ")"
            + r"(?![A-Za-z0-9_+#]|\.[A-Za-z0-9_+#.])"
        )

        patterns[canonical] = re.compile(
            pattern, re.IGNORECASE
        )

    return patterns


def extract_skills(text: str) -> dict:
    if not isinstance(text, str):
        raise TypeError("Resume text must be a string")

    canonical_skills: set[str] = set()
    matched_aliases: set[str] = set()

    for canonical, pattern in compile_patterns().items():
        for match in pattern.finditer(text):
            canonical_skills.add(canonical)
            matched_aliases.add(match.group())

    result = SkillExtractionResult(
        canonical_skills=sorted(canonical_skills),
        matched_aliases=sorted(matched_aliases),
    )

    return result.model_dump()
