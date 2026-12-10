"""Domain schemas shared by every service and pipeline."""

from talentmatch.schemas.entities import (
    ALLOWED_EVENTS,
    Application,
    Candidate,
    CandidatePII,
    Company,
    Education,
    EventContext,
    InteractionEvent,
    Job,
    Recruiter,
    SkillClaim,
    SkillRequirement,
)

__all__ = [
    "ALLOWED_EVENTS",
    "Application",
    "Candidate",
    "CandidatePII",
    "Company",
    "Education",
    "EventContext",
    "InteractionEvent",
    "Job",
    "Recruiter",
    "SkillClaim",
    "SkillRequirement",
]
