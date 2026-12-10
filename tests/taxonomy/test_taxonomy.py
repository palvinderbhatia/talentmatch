"""Integrity checks on the curated seed and the committed build output."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
from pydantic import ValidationError

from talentmatch.paths import SEED_SKILLS_PATH
from talentmatch.schemas.enums import SkillCategory
from talentmatch.taxonomy import SkillMatcher, Taxonomy
from talentmatch.taxonomy.models import Skill


def test_seed_builds_a_collision_free_matcher(seed: Taxonomy) -> None:
    SkillMatcher(seed)


def test_seed_has_every_category(seed: Taxonomy) -> None:
    used = {s.category for s in seed.skills}
    missing = set(SkillCategory) - used
    assert not missing, f"categories without skills: {missing}"


def test_seed_is_curated_only(seed: Taxonomy) -> None:
    assert all(s.source == "curated" for s in seed.skills)


def test_seed_strict_aliases_have_uppercase(seed: Taxonomy) -> None:
    # A strict alias that is all lowercase would match ordinary prose ("go", "spring").
    for s in seed.skills:
        for a in s.strict_aliases:
            assert a != a.lower(), f"{s.id}: strict alias {a!r} should be cased"


def test_built_taxonomy_is_in_sync_with_seed(taxonomy: Taxonomy) -> None:
    """Fails when seed_skills.yaml was edited without re-running `tm-build-taxonomy`."""
    seed_sha = hashlib.sha256(SEED_SKILLS_PATH.read_bytes()).hexdigest()
    assert taxonomy.seed_sha256 == seed_sha, "run: uv run tm-build-taxonomy"


def test_built_taxonomy_contains_every_seed_skill(seed: Taxonomy, taxonomy: Taxonomy) -> None:
    assert set(seed.ids()) <= set(taxonomy.ids())


def test_onet_enrichment_present(taxonomy: Taxonomy) -> None:
    assert taxonomy.onet_version == "31.0"
    python = taxonomy.get("python")
    assert python.hot_technology
    assert "15-1252.00" in python.onet_occupations  # Software Developers


def test_get_unknown_raises(taxonomy: Taxonomy) -> None:
    with pytest.raises(KeyError, match="unknown skill"):
        taxonomy.get("cobol_on_cogs")


def test_duplicate_ids_rejected() -> None:
    s = Skill(id="a", name="A", category=SkillCategory.TOOL)
    with pytest.raises(ValidationError, match="duplicate"):
        Taxonomy(version="t", skills=[s, s])


def test_unknown_related_rejected() -> None:
    s = Skill(id="a", name="A", category=SkillCategory.TOOL, related=["b"])
    with pytest.raises(ValidationError, match="unknown related"):
        Taxonomy(version="t", skills=[s])


def test_roundtrip(tmp_path: Path, taxonomy: Taxonomy) -> None:
    out = tmp_path / "skills.json"
    taxonomy.save(out)
    assert Taxonomy.load(out) == taxonomy
