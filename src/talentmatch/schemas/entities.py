"""Core domain entities: the contract every service and pipeline speaks.

Design notes
------------
* Records are immutable (``frozen``) and reject unknown fields (``extra="forbid"``) so schema
  drift fails loudly at the boundary instead of silently downstream.
* Identifiers carry a type prefix (``cand_``, ``job_``...) which makes logs self-describing
  and prevents joining a job id against a candidate table by mistake.
* Personal data lives in :class:`CandidatePII`, separate from :class:`Candidate`.
  Models and feature pipelines only ever see ``Candidate`` (requirement NFR-S3).
* Money is CTC in LPA (lakhs per annum). Experience is in years (float).
* All timestamps are timezone-aware (UTC in storage).
"""

from __future__ import annotations

from typing import Annotated, Self

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    EmailStr,
    Field,
    StringConstraints,
    model_validator,
)

from talentmatch.schemas.enums import (
    ActorType,
    ApplicationStatus,
    City,
    CompanySize,
    CompanyType,
    EducationLevel,
    EventType,
    Industry,
    JobStatus,
    NoticePeriod,
    Proficiency,
    RoleFamily,
    Seniority,
    Surface,
    TargetType,
    WorkMode,
)

# ----------------------------------------------------------------------------- id types
CandidateId = Annotated[str, StringConstraints(pattern=r"^cand_[0-9a-z]+$")]
CompanyId = Annotated[str, StringConstraints(pattern=r"^comp_[0-9a-z]+$")]
RecruiterId = Annotated[str, StringConstraints(pattern=r"^rec_[0-9a-z]+$")]
JobId = Annotated[str, StringConstraints(pattern=r"^job_[0-9a-z]+$")]
ApplicationId = Annotated[str, StringConstraints(pattern=r"^app_[0-9a-z]+$")]
SkillId = Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9_]*$", max_length=64)]

Years = Annotated[float, Field(ge=0, le=50)]
Lpa = Annotated[float, Field(ge=0, le=500)]  # CTC in lakhs per annum
NonEmptyStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]

ID_PATTERNS: dict[TargetType | ActorType, str] = {
    TargetType.JOB: "job_",
    TargetType.CANDIDATE: "cand_",
    ActorType.CANDIDATE: "cand_",
    ActorType.RECRUITER: "rec_",
}


class _Record(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)


# ----------------------------------------------------------------------------- skills
class SkillClaim(_Record):
    """A skill attached to a candidate, normalized to a taxonomy id."""

    skill_id: SkillId
    years: Years | None = None
    proficiency: Proficiency | None = None


class SkillRequirement(_Record):
    """A skill requested by a job. ``min_years`` is optional (most JDs don't state it)."""

    skill_id: SkillId
    min_years: Years | None = None


def _ensure_unique(skill_ids: list[str], what: str) -> None:
    dupes = {s for s in skill_ids if skill_ids.count(s) > 1}
    if dupes:
        raise ValueError(f"duplicate {what}: {sorted(dupes)}")


# ----------------------------------------------------------------------------- candidate
class Education(_Record):
    level: EducationLevel
    field_of_study: NonEmptyStr
    institution: NonEmptyStr | None = None
    graduation_year: Annotated[int, Field(ge=1970, le=2035)] | None = None


class CandidatePII(_Record):
    """Personal data. Stored encrypted and separately; never used as a model feature."""

    candidate_id: CandidateId
    full_name: NonEmptyStr
    email: EmailStr
    phone: Annotated[str, StringConstraints(pattern=r"^\+?[0-9 \-]{8,16}$")] | None = None


class Candidate(_Record):
    candidate_id: CandidateId
    headline: NonEmptyStr  # e.g. "Senior Backend Engineer"
    role_family: RoleFamily
    total_experience_years: Years
    skills: list[SkillClaim] = Field(min_length=1)
    current_city: City
    preferred_cities: list[City] = Field(default_factory=list)
    open_to_remote: bool = False
    current_ctc_lpa: Lpa | None = None  # None for freshers
    expected_ctc_lpa: Lpa
    notice_period: NoticePeriod
    education: list[Education] = Field(default_factory=list)
    created_at: AwareDatetime
    last_active_at: AwareDatetime

    @property
    def seniority(self) -> Seniority:
        return Seniority.from_years(self.total_experience_years)

    @property
    def skill_ids(self) -> set[str]:
        return {s.skill_id for s in self.skills}

    @model_validator(mode="after")
    def _check(self) -> Self:
        _ensure_unique([s.skill_id for s in self.skills], "skills")
        if len(set(self.preferred_cities)) != len(self.preferred_cities):
            raise ValueError("duplicate preferred_cities")
        if self.last_active_at < self.created_at:
            raise ValueError("last_active_at precedes created_at")
        for s in self.skills:
            if s.years is not None and s.years > self.total_experience_years + 1:
                # +1 tolerance: college projects / internships often predate formal experience
                raise ValueError(
                    f"skill {s.skill_id} years ({s.years}) exceed total experience "
                    f"({self.total_experience_years})"
                )
        return self


# ----------------------------------------------------------------------------- company/job
class Company(_Record):
    company_id: CompanyId
    name: NonEmptyStr
    company_type: CompanyType
    size: CompanySize
    industry: Industry
    hq_city: City


class Recruiter(_Record):
    recruiter_id: RecruiterId
    company_id: CompanyId


class Job(_Record):
    job_id: JobId
    company_id: CompanyId
    recruiter_id: RecruiterId
    title: NonEmptyStr
    role_family: RoleFamily
    seniority: Seniority
    required_skills: list[SkillRequirement] = Field(min_length=1)
    nice_to_have_skills: list[SkillRequirement] = Field(default_factory=list)
    min_experience_years: Years
    max_experience_years: Years
    min_ctc_lpa: Lpa | None = None  # many Indian JDs say "not disclosed"
    max_ctc_lpa: Lpa | None = None
    locations: list[City] = Field(default_factory=list)
    work_mode: WorkMode
    openings: Annotated[int, Field(ge=1, le=500)] = 1
    max_notice_period: NoticePeriod | None = None
    description: str = ""
    status: JobStatus = JobStatus.OPEN
    posted_at: AwareDatetime
    expires_at: AwareDatetime

    @property
    def required_skill_ids(self) -> set[str]:
        return {s.skill_id for s in self.required_skills}

    @property
    def nice_to_have_skill_ids(self) -> set[str]:
        return {s.skill_id for s in self.nice_to_have_skills}

    @model_validator(mode="after")
    def _check(self) -> Self:
        req = [s.skill_id for s in self.required_skills]
        nice = [s.skill_id for s in self.nice_to_have_skills]
        _ensure_unique(req, "required_skills")
        _ensure_unique(nice, "nice_to_have_skills")
        if overlap := set(req) & set(nice):
            raise ValueError(f"skills both required and nice-to-have: {sorted(overlap)}")
        if self.min_experience_years > self.max_experience_years:
            raise ValueError("min_experience_years > max_experience_years")
        if (self.min_ctc_lpa is None) != (self.max_ctc_lpa is None):
            raise ValueError("min_ctc_lpa and max_ctc_lpa must both be set or both be None")
        if (
            self.min_ctc_lpa is not None
            and self.max_ctc_lpa is not None
            and self.min_ctc_lpa > self.max_ctc_lpa
        ):
            raise ValueError("min_ctc_lpa > max_ctc_lpa")
        if self.work_mode is not WorkMode.REMOTE and not self.locations:
            raise ValueError("onsite/hybrid jobs need at least one location")
        if len(set(self.locations)) != len(self.locations):
            raise ValueError("duplicate locations")
        if self.expires_at <= self.posted_at:
            raise ValueError("expires_at must be after posted_at")
        return self

    def is_live(self, at: AwareDatetime) -> bool:
        return self.status is JobStatus.OPEN and self.posted_at <= at < self.expires_at


# ----------------------------------------------------------------------------- funnel
class Application(_Record):
    application_id: ApplicationId
    candidate_id: CandidateId
    job_id: JobId
    status: ApplicationStatus = ApplicationStatus.APPLIED
    applied_at: AwareDatetime
    updated_at: AwareDatetime

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.updated_at < self.applied_at:
            raise ValueError("updated_at precedes applied_at")
        return self


class EventContext(_Record):
    """Serving context logged with every event; required for attribution and debiasing."""

    surface: Surface
    request_id: NonEmptyStr | None = None
    position: Annotated[int, Field(ge=0)] | None = None  # 0-based rank in the shown list
    model_version: NonEmptyStr | None = None
    experiment_arm: NonEmptyStr | None = None


# Which actor may emit which event, and on which target.
ALLOWED_EVENTS: dict[EventType, tuple[ActorType, TargetType]] = {
    EventType.IMPRESSION: (ActorType.CANDIDATE, TargetType.JOB),
    EventType.CLICK: (ActorType.CANDIDATE, TargetType.JOB),
    EventType.SAVE: (ActorType.CANDIDATE, TargetType.JOB),
    EventType.APPLY: (ActorType.CANDIDATE, TargetType.JOB),
    EventType.DISMISS: (ActorType.CANDIDATE, TargetType.JOB),
    EventType.PROFILE_VIEW: (ActorType.RECRUITER, TargetType.CANDIDATE),
    EventType.SHORTLIST: (ActorType.RECRUITER, TargetType.CANDIDATE),
    EventType.REJECT: (ActorType.RECRUITER, TargetType.CANDIDATE),
    EventType.INTERVIEW: (ActorType.RECRUITER, TargetType.CANDIDATE),
    EventType.OFFER: (ActorType.RECRUITER, TargetType.CANDIDATE),
    EventType.HIRE: (ActorType.RECRUITER, TargetType.CANDIDATE),
}


class InteractionEvent(_Record):
    """One behavioural event. The unit written to the event stream and the offline log.

    Recruiter events on a candidate also carry ``job_id``: a shortlist is always *for* a job.
    """

    event_id: NonEmptyStr
    ts: AwareDatetime
    actor_type: ActorType
    actor_id: NonEmptyStr
    event_type: EventType
    target_type: TargetType
    target_id: NonEmptyStr
    job_id: JobId | None = None
    context: EventContext

    @model_validator(mode="after")
    def _check(self) -> Self:
        actor, target = ALLOWED_EVENTS[self.event_type]
        if (self.actor_type, self.target_type) != (actor, target):
            raise ValueError(
                f"{self.event_type} must be {actor} -> {target}, "
                f"got {self.actor_type} -> {self.target_type}"
            )
        if not self.actor_id.startswith(ID_PATTERNS[self.actor_type]):
            raise ValueError(f"actor_id {self.actor_id!r} does not match {self.actor_type}")
        if not self.target_id.startswith(ID_PATTERNS[self.target_type]):
            raise ValueError(f"target_id {self.target_id!r} does not match {self.target_type}")
        if self.actor_type is ActorType.RECRUITER and self.job_id is None:
            raise ValueError("recruiter events must reference the job_id they relate to")
        return self
