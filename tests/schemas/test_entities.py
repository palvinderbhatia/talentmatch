from __future__ import annotations

from datetime import timedelta
from typing import Any

import pytest
from pydantic import ValidationError

from talentmatch.schemas import (
    Application,
    Candidate,
    CandidatePII,
    EventContext,
    InteractionEvent,
    Job,
)
from talentmatch.schemas.enums import Seniority, Surface
from tests.conftest import T0

# ----------------------------------------------------------------------------- candidate


def test_valid_candidate(candidate_data: dict[str, Any]) -> None:
    c = Candidate.model_validate(candidate_data)
    assert c.seniority is Seniority.MID
    assert c.skill_ids == {"java", "spring_boot", "kafka"}


def test_candidate_roundtrips_through_json(candidate_data: dict[str, Any]) -> None:
    c = Candidate.model_validate(candidate_data)
    assert Candidate.model_validate_json(c.model_dump_json()) == c


def test_candidate_is_immutable(candidate_data: dict[str, Any]) -> None:
    c = Candidate.model_validate(candidate_data)
    with pytest.raises(ValidationError):
        c.expected_ctc_lpa = 99  # type: ignore[misc]


@pytest.mark.parametrize(
    ("patch", "error"),
    [
        ({"candidate_id": "job_1"}, "candidate_id"),
        ({"skills": []}, "skills"),
        ({"skills": [{"skill_id": "java"}, {"skill_id": "java"}]}, "duplicate skills"),
        ({"skills": [{"skill_id": "java", "years": 9}]}, "exceed total experience"),
        ({"preferred_cities": ["pune", "pune"]}, "duplicate preferred_cities"),
        ({"current_city": "london"}, "current_city"),
        ({"expected_ctc_lpa": -1}, "expected_ctc_lpa"),
        ({"last_active_at": T0 - timedelta(days=1)}, "precedes created_at"),
        ({"unknown_field": 1}, "unknown_field"),
    ],
)
def test_invalid_candidate(
    candidate_data: dict[str, Any], patch: dict[str, Any], error: str
) -> None:
    with pytest.raises(ValidationError, match=error):
        Candidate.model_validate(candidate_data | patch)


def test_naive_datetime_rejected(candidate_data: dict[str, Any]) -> None:
    with pytest.raises(ValidationError, match="timezone"):
        Candidate.model_validate(candidate_data | {"created_at": T0.replace(tzinfo=None)})


def test_pii_is_separate_from_candidate(candidate_data: dict[str, Any]) -> None:
    pii_fields = set(CandidatePII.model_fields) - {"candidate_id"}
    assert pii_fields.isdisjoint(Candidate.model_fields), "PII must never sit on Candidate"
    with pytest.raises(ValidationError):
        Candidate.model_validate(candidate_data | {"email": "x@example.com"})


def test_pii_validates_email() -> None:
    with pytest.raises(ValidationError, match="email"):
        CandidatePII(candidate_id="cand_1", full_name="A B", email="not-an-email")


# ----------------------------------------------------------------------------- job


def test_valid_job(job_data: dict[str, Any]) -> None:
    j = Job.model_validate(job_data)
    assert j.required_skill_ids == {"java", "spring_boot"}
    assert j.is_live(T0 + timedelta(days=1))
    assert not j.is_live(T0 + timedelta(days=31))


@pytest.mark.parametrize(
    ("patch", "error"),
    [
        ({"required_skills": []}, "required_skills"),
        ({"nice_to_have_skills": [{"skill_id": "java"}]}, "both required and nice-to-have"),
        ({"min_experience_years": 9}, "min_experience_years > max"),
        ({"min_ctc_lpa": 40}, "min_ctc_lpa > max_ctc_lpa"),
        ({"min_ctc_lpa": None}, "both be set"),
        ({"locations": []}, "at least one location"),
        ({"expires_at": T0}, "expires_at must be after"),
    ],
)
def test_invalid_job(job_data: dict[str, Any], patch: dict[str, Any], error: str) -> None:
    with pytest.raises(ValidationError, match=error):
        Job.model_validate(job_data | patch)


def test_remote_job_needs_no_location(job_data: dict[str, Any]) -> None:
    Job.model_validate(job_data | {"work_mode": "remote", "locations": []})


def test_undisclosed_salary_allowed(job_data: dict[str, Any]) -> None:
    j = Job.model_validate(job_data | {"min_ctc_lpa": None, "max_ctc_lpa": None})
    assert j.min_ctc_lpa is None


# ----------------------------------------------------------------------------- funnel/events


def test_application_timestamps() -> None:
    with pytest.raises(ValidationError, match="precedes"):
        Application(
            application_id="app_1",
            candidate_id="cand_1",
            job_id="job_1",
            applied_at=T0,
            updated_at=T0 - timedelta(hours=1),
        )


def _event(**kw: Any) -> InteractionEvent:
    base: dict[str, Any] = {
        "event_id": "evt_1",
        "ts": T0,
        "actor_type": "candidate",
        "actor_id": "cand_1",
        "event_type": "apply",
        "target_type": "job",
        "target_id": "job_1",
        "context": EventContext(surface=Surface.CANDIDATE_FEED, position=3, model_version="v1"),
    }
    return InteractionEvent.model_validate(base | kw)


def test_valid_candidate_event() -> None:
    assert _event().context.position == 3


def test_valid_recruiter_event() -> None:
    e = _event(
        actor_type="recruiter",
        actor_id="rec_1",
        event_type="shortlist",
        target_type="candidate",
        target_id="cand_1",
        job_id="job_1",
    )
    assert e.job_id == "job_1"


@pytest.mark.parametrize(
    ("patch", "error"),
    [
        ({"event_type": "shortlist"}, "must be recruiter -> candidate"),
        ({"actor_id": "rec_1"}, "does not match candidate"),
        ({"target_id": "cand_9"}, "does not match job"),
    ],
)
def test_invalid_event(patch: dict[str, Any], error: str) -> None:
    with pytest.raises(ValidationError, match=error):
        _event(**patch)


def test_recruiter_event_requires_job() -> None:
    with pytest.raises(ValidationError, match="job_id"):
        _event(
            actor_type="recruiter",
            actor_id="rec_1",
            event_type="reject",
            target_type="candidate",
            target_id="cand_1",
        )
