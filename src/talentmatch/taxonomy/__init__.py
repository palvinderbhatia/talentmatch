"""Skill taxonomy: canonical skills, aliases and the matcher that maps text to skill ids."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from talentmatch.paths import SKILLS_PATH
from talentmatch.taxonomy.matcher import SkillMatch, SkillMatcher, SkillMention
from talentmatch.taxonomy.models import Skill, Taxonomy, TaxonomyError


@lru_cache(maxsize=4)
def load_taxonomy(path: Path = SKILLS_PATH) -> Taxonomy:
    """Load the built taxonomy (``skills.json``). Cached: it is read-only at runtime."""
    return Taxonomy.load(path)


@lru_cache(maxsize=4)
def load_matcher(path: Path = SKILLS_PATH) -> SkillMatcher:
    return SkillMatcher(load_taxonomy(path))


__all__ = [
    "Skill",
    "SkillMatch",
    "SkillMatcher",
    "SkillMention",
    "Taxonomy",
    "TaxonomyError",
    "load_matcher",
    "load_taxonomy",
]
