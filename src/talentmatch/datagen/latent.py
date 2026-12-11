"""Latent ground truth: the hidden "true" attributes behind every synthetic entity.

The observed records (:mod:`talentmatch.schemas.entities`) are a noisy rendering of these:
candidates omit skills they have, list skills they barely know, and round their
experience; jobs post a narrower experience band and a lower pay band than they would
accept. Models and feature pipelines must never read these tables. Only the behaviour
simulator and offline evaluation (oracle metrics) may. They are written to a separate
``oracle/`` directory to make that boundary visible.
"""

from __future__ import annotations

from typing import Annotated, Self

from pydantic import Field, model_validator

from talentmatch.schemas.entities import (
    CandidateId,
    CompanyId,
    JobId,
    Lpa,
    SkillId,
    Years,
    _ensure_unique,
    _Record,
)
from talentmatch.schemas.enums import City, CompanyType, RoleFamily

Unit = Annotated[float, Field(ge=0, le=1)]


class SkillLevel(_Record):
    """True proficiency in a skill, 0 (none) to 1 (expert)."""

    skill_id: SkillId
    level: Unit


class SkillWeight(_Record):
    """How much a job really cares about a skill. Required skills weigh more."""

    skill_id: SkillId
    weight: Annotated[float, Field(gt=0, le=1)]
    required: bool


class CandidateLatent(_Record):
    candidate_id: CandidateId
    role_family: RoleFamily
    true_experience_years: Years
    ability: float  # general competence, standard normal
    skills: list[SkillLevel] = Field(min_length=1)
    current_company_type: CompanyType | None  # None for freshers without a job
    preferred_cities: list[City]  # where they would actually work
    open_to_remote: bool
    min_acceptable_ctc_lpa: Lpa  # walk-away pay, below the stated expectation
    preferred_company_types: list[CompanyType] = Field(min_length=1)
    activity_rate: Annotated[float, Field(gt=0)]  # sessions per week
    responsiveness: Unit  # P(replies to a recruiter)
    seeking_intent: Unit  # 0 = passive, 1 = actively searching

    @model_validator(mode="after")
    def _check(self) -> Self:
        _ensure_unique([s.skill_id for s in self.skills], "latent skills")
        return self

    def skill_levels(self) -> dict[str, float]:
        return {s.skill_id: s.level for s in self.skills}


class CompanyLatent(_Record):
    company_id: CompanyId
    brand: float  # attractiveness to candidates, z-score
    pay_multiplier: Annotated[float, Field(gt=0)]


class JobLatent(_Record):
    job_id: JobId
    skills: list[SkillWeight] = Field(min_length=1)
    true_min_experience_years: Years
    true_max_experience_years: Years
    budget_max_lpa: Lpa  # the most the company will pay, posted or not
    attractiveness: float  # brand + role-specific appeal, z-score
    selectivity: float  # how high the bar is, z-score

    @model_validator(mode="after")
    def _check(self) -> Self:
        _ensure_unique([s.skill_id for s in self.skills], "latent job skills")
        if self.true_min_experience_years > self.true_max_experience_years:
            raise ValueError("true_min_experience_years > true_max_experience_years")
        if not any(s.required for s in self.skills):
            raise ValueError("a job needs at least one required skill")
        return self
