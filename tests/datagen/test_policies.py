from collections import Counter
from datetime import timedelta
from typing import Any

import numpy as np
import pytest

from talentmatch.datagen.policies import (
    FeedContext,
    PopularityPolicy,
    RandomPolicy,
    RoleMatchPolicy,
    location_ok,
)
from talentmatch.schemas.entities import Candidate, Job
from talentmatch.schemas.enums import RoleFamily
from tests.conftest import T0


def _job(job_data: dict[str, Any], i: int, **kw: Any) -> Job:
    data = {**job_data, "job_id": f"job_{i:06d}", "posted_at": T0 + timedelta(hours=i), **kw}
    data["expires_at"] = data["posted_at"] + timedelta(days=30)
    return Job.model_validate(data)


@pytest.fixture
def candidate(candidate_data: dict[str, Any]) -> Candidate:
    return Candidate.model_validate(
        {**candidate_data, "current_city": "pune", "preferred_cities": [], "open_to_remote": False}
    )


@pytest.fixture
def jobs(job_data: dict[str, Any]) -> list[Job]:
    out = []
    for i in range(1, 41):
        role = "backend" if i % 2 else "frontend"
        city = "pune" if i % 4 == 1 else "chennai"
        out.append(_job(job_data, i, role_family=role, locations=[city]))
    return out


def test_location_ok(candidate: Candidate, job_data: dict[str, Any]) -> None:
    assert location_ok(candidate, _job(job_data, 1, locations=["pune"]))
    assert not location_ok(candidate, _job(job_data, 2, locations=["chennai"]))
    assert not location_ok(candidate, _job(job_data, 3, work_mode="remote", locations=[]))
    ncr = Candidate.model_validate({**candidate.model_dump(), "current_city": "noida"})
    assert location_ok(ncr, _job(job_data, 4, locations=["gurugram"]))  # same metro


def test_role_match_prefers_role_location_then_recency(
    candidate: Candidate, jobs: list[Job]
) -> None:
    ctx = FeedContext.build(jobs, Counter())
    feed = RoleMatchPolicy(epsilon=0).rank(candidate, ctx, 5, set(), np.random.default_rng(0))
    assert all(j.role_family is RoleFamily.BACKEND for j in feed)
    in_pune = [j for j in feed if j.locations == ["pune"]]
    assert feed[: len(in_pune)] == in_pune  # location-compatible first
    assert in_pune == sorted(in_pune, key=lambda j: j.posted_at, reverse=True)


def test_role_match_exploration_adds_random_jobs(candidate: Candidate, jobs: list[Job]) -> None:
    ctx = FeedContext.build(jobs, Counter())
    rng = np.random.default_rng(1)
    feeds = [RoleMatchPolicy(epsilon=0.5).rank(candidate, ctx, 6, set(), rng) for _ in range(20)]
    assert any(j.role_family is not RoleFamily.BACKEND for f in feeds for j in f)
    assert all(len(f) == len({j.job_id for j in f}) == 6 for f in feeds)


@pytest.mark.parametrize("policy", [RandomPolicy(), PopularityPolicy(), RoleMatchPolicy()])
def test_policies_respect_exclusions(candidate: Candidate, jobs: list[Job], policy: Any) -> None:
    ctx = FeedContext.build(jobs, Counter())
    excluded = {j.job_id for j in jobs[:30]}
    feed = policy.rank(candidate, ctx, 10, excluded, np.random.default_rng(0))
    assert feed
    assert not {j.job_id for j in feed} & excluded
    assert len(feed) == len({j.job_id for j in feed})


def test_popularity_favours_applied_jobs(candidate: Candidate, jobs: list[Job]) -> None:
    counts = Counter({jobs[0].job_id: 500, jobs[1].job_id: 400})
    ctx = FeedContext.build(jobs, counts)
    assert ctx.popular[:2] == jobs[:2]
    rng = np.random.default_rng(0)
    policy = PopularityPolicy()
    shown = Counter(j.job_id for _ in range(50) for j in policy.rank(candidate, ctx, 3, set(), rng))
    assert shown[jobs[0].job_id] == 50


def test_policies_handle_empty_pool(candidate: Candidate) -> None:
    ctx = FeedContext.build([], Counter())
    rng = np.random.default_rng(0)
    for policy in (RandomPolicy(), PopularityPolicy(), RoleMatchPolicy()):
        assert policy.rank(candidate, ctx, 5, set(), rng) == []
