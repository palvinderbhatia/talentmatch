from __future__ import annotations

import pytest

from talentmatch.schemas.enums import SkillCategory
from talentmatch.taxonomy import Skill, SkillMatcher, Taxonomy, TaxonomyError

# ----------------------------------------------------------------------------- free text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Worked on Python, Django and PostgreSQL", ["python", "django", "postgresql"]),
        ("Built apps in React Native and React.js", ["react_native", "react"]),
        ("Deployed on Google Cloud Platform with K8s", ["gcp", "kubernetes"]),
        ("Strong in DSA, OOPS and LLD", ["dsa", "oop", "system_design"]),
        ("Experience with CI/CD using Jenkins", ["ci_cd", "jenkins"]),
        ("C++, C# and .NET Core", ["cpp", "csharp", "dotnet"]),
        ("Node.js, NodeJS, node js", ["nodejs"]),
        ("ms sql server and t-sql", ["sql_server", "tsql"]),
        ("Spark, PySpark on Databricks", ["apache_spark", "pyspark", "databricks"]),
        (
            "GenAI / RAG with LangChain and a vector db",
            ["generative_ai", "rag", "langchain", "vector_database"],
        ),
        ("Did VAPT using Burp Suite", ["penetration_testing", "burp_suite"]),
    ],
)
def test_extract(matcher: SkillMatcher, text: str, expected: list[str]) -> None:
    assert matcher.extract_ids(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Backend services in Go and Rust", ["go", "rust"]),
        ("We go to great lengths to test", []),
        ("Statistics in R and Python", ["statistics", "r", "python"]),
        ("Designed REST APIs", ["rest_api"]),
        ("Please rest assured we care", []),
        ("API testing with REST Assured", ["api_testing", "rest_assured"]),
        ("Spring and Spring Boot", ["spring", "spring_boot"]),
        ("Plans for spring", []),
    ],
)
def test_strict_aliases_need_exact_case(
    matcher: SkillMatcher, text: str, expected: list[str]
) -> None:
    got = matcher.extract_ids(text)
    for sid in expected:
        assert sid in got
    if not expected:
        assert got == []


def test_strict_r_matches_only_uppercase(matcher: SkillMatcher) -> None:
    assert "r" in matcher.extract_ids("Modeling in R and SAS")
    assert "r" not in matcher.extract_ids("r u available")


def test_java_does_not_match_javascript(matcher: SkillMatcher) -> None:
    assert matcher.extract_ids("JavaScript and Java Script") == ["javascript"]


def test_mention_offsets(matcher: SkillMatcher) -> None:
    text = "Skills: Google Cloud Platform, k8s."
    mentions = matcher.extract(text)
    assert [text[m.start : m.end] for m in mentions] == ["Google Cloud Platform", "k8s"]
    assert [m.surface for m in mentions] == ["Google Cloud Platform", "k8s"]


def test_extract_empty(matcher: SkillMatcher) -> None:
    assert matcher.extract("") == []


# ----------------------------------------------------------------------------- lookup


@pytest.mark.parametrize(
    ("term", "skill_id", "method"),
    [
        ("Python", "python", "alias"),
        ("reactjs", "react", "alias"),
        ("Go", "go", "strict"),
        ("go", "go", "strict_ci"),
        ("Kubernates", "kubernetes", "fuzzy"),
        ("Postgress", "postgresql", "fuzzy"),
        ("JSON", "onet_json", "alias"),
    ],
)
def test_lookup(matcher: SkillMatcher, term: str, skill_id: str, method: str) -> None:
    m = matcher.lookup(term)
    assert m is not None
    assert (m.skill_id, m.method) == (skill_id, method)


@pytest.mark.parametrize("term", ["", "   ", "javafx", "underwater basket weaving"])
def test_lookup_misses(matcher: SkillMatcher, term: str) -> None:
    assert matcher.lookup(term) is None


def test_fuzzy_can_be_disabled(matcher: SkillMatcher) -> None:
    assert matcher.lookup("Kubernates", fuzzy=False) is None


def test_short_terms_never_fuzzy(matcher: SkillMatcher) -> None:
    # "jav" is within edit distance of "java" but too short to trust
    assert matcher.lookup("jav") is None


# ----------------------------------------------------------------------------- collisions


def _skill(sid: str, **kw: object) -> Skill:
    return Skill.model_validate({"id": sid, "name": sid.title(), "category": "tool"} | kw)


def test_alias_collision_detected() -> None:
    tax = Taxonomy(
        version="t",
        skills=[_skill("aaa", aliases=["shared"]), _skill("bbb", aliases=["Shared"])],
    )
    with pytest.raises(TaxonomyError, match="shared"):
        SkillMatcher(tax)


def test_strict_alias_cannot_shadow_alias() -> None:
    tax = Taxonomy(
        version="t",
        skills=[_skill("aaa", aliases=["go"]), _skill("bbb", strict_aliases=["Go"])],
    )
    with pytest.raises(TaxonomyError, match="strict"):
        SkillMatcher(tax)


def test_variant_collision_detected() -> None:
    tax = Taxonomy(
        version="t", skills=[_skill("aaa", aliases=["foo.js"]), _skill("bbb", aliases=["foojs"])]
    )
    with pytest.raises(TaxonomyError, match="foojs"):
        SkillMatcher(tax)


def test_category_enum_used() -> None:
    assert _skill("x").category is SkillCategory.TOOL
