"""Skill taxonomy data model."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, model_validator

from talentmatch.schemas.entities import SkillId
from talentmatch.schemas.enums import SkillCategory


class TaxonomyError(ValueError):
    """Raised when the taxonomy is internally inconsistent."""


class Skill(BaseModel):
    """A canonical skill.

    ``aliases`` match case-insensitively anywhere in text.
    ``strict_aliases`` are ambiguous with ordinary words ("Go", "R", "C", "Spring") and only
    match with exact casing in free text. In single-term lookups (e.g. a structured skills
    list) they also match case-insensitively, since the term is already known to be a skill.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: SkillId
    name: str = Field(min_length=1)
    category: SkillCategory
    aliases: list[str] = Field(default_factory=list)
    strict_aliases: list[str] = Field(default_factory=list)
    related: list[SkillId] = Field(default_factory=list)
    onet_names: list[str] = Field(default_factory=list)  # explicit O*NET example mappings
    source: Literal["curated", "onet"] = "curated"
    hot_technology: bool = False  # O*NET "Hot Technology": frequently in employer postings
    in_demand: bool = False  # O*NET "In Demand" for at least one occupation
    onet_occupations: list[str] = Field(default_factory=list)  # O*NET-SOC codes

    def matchable_aliases(self) -> list[str]:
        """Case-insensitive aliases, including the display name unless it is strict."""
        names = [] if self.name in self.strict_aliases else [self.name]
        return list(dict.fromkeys([*names, *self.aliases]))


class Taxonomy(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    version: str
    onet_version: str | None = None
    seed_sha256: str | None = None
    skills: list[Skill]

    _by_id: dict[str, Skill] = PrivateAttr(default_factory=dict)

    @model_validator(mode="after")
    def _check(self) -> Self:
        by_id: dict[str, Skill] = {}
        for s in self.skills:
            if s.id in by_id:
                raise TaxonomyError(f"duplicate skill id: {s.id}")
            by_id[s.id] = s
        for s in self.skills:
            missing = [r for r in s.related if r not in by_id]
            if missing:
                raise TaxonomyError(f"{s.id}: unknown related ids {missing}")
            if s.id in s.related:
                raise TaxonomyError(f"{s.id}: lists itself as related")
        self._by_id = by_id
        return self

    def __len__(self) -> int:
        return len(self.skills)

    def __contains__(self, skill_id: object) -> bool:
        return skill_id in self._by_id

    def get(self, skill_id: str) -> Skill:
        try:
            return self._by_id[skill_id]
        except KeyError:
            raise KeyError(f"unknown skill id: {skill_id}") from None

    def ids(self) -> list[str]:
        return [s.id for s in self.skills]

    # ------------------------------------------------------------------ io
    @classmethod
    def load_seed(cls, path: Path) -> Self:
        with path.open(encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        return cls.model_validate(raw)

    @classmethod
    def load(cls, path: Path) -> Self:
        return cls.model_validate_json(path.read_text(encoding="utf-8"))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = self.model_dump(mode="json", exclude_defaults=False)
        path.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
