"""Logging policies: what the platform shows a candidate before any model exists.

The simulator logs which policy produced each impression (``model_version``) and which
experiment arm the candidate was in. Mixing policies across arms is deliberate:

* ``role_match_v0``: the production heuristic. Same role family, location-compatible
  first, newest first, with a few random exploration slots. Its logs are biased toward
  what it already likes, like any real system's.
* ``random``: uniformly random live jobs. A small randomized arm is what makes unbiased
  offline evaluation and position-bias estimation possible later.
* ``popularity``: most-applied live jobs. Creates the rich-get-richer skew real feeds have.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from talentmatch.schemas.entities import Candidate, Job
from talentmatch.schemas.enums import RoleFamily, WorkMode


@dataclass
class FeedContext:
    """Live jobs, indexed the ways policies need. Rebuilt once per simulated day, like
    the batch-refreshed candidate pools of a real feed."""

    jobs: Sequence[Job]
    by_role: Mapping[RoleFamily, Sequence[Job]]  # newest first
    popular: Sequence[Job]  # most-applied first
    apply_counts: Counter[str]

    @classmethod
    def build(cls, live: Sequence[Job], apply_counts: Counter[str], pool: int = 200) -> FeedContext:
        newest = sorted(live, key=lambda j: (-j.posted_at.timestamp(), j.job_id))
        by_role: dict[RoleFamily, list[Job]] = {}
        for j in newest:
            by_role.setdefault(j.role_family, []).append(j)
        popular = sorted(live, key=lambda j: (-apply_counts[j.job_id], j.job_id))[:pool]
        return cls(jobs=live, by_role=by_role, popular=popular, apply_counts=apply_counts)


class Policy(Protocol):
    name: str

    def rank(
        self,
        candidate: Candidate,
        ctx: FeedContext,
        k: int,
        exclude: set[str],
        rng: np.random.Generator,
    ) -> list[Job]: ...


def _sample(rng: np.random.Generator, jobs: Sequence[Job], k: int, exclude: set[str]) -> list[Job]:
    """Up to k distinct jobs not in ``exclude``, uniformly at random."""
    if not jobs or k <= 0:
        return []
    out: list[Job] = []
    seen: set[str] = set()
    tries = 0
    while len(out) < k and tries < 4 * k + 20:
        j = jobs[int(rng.integers(len(jobs)))]
        tries += 1
        if j.job_id in exclude or j.job_id in seen:
            continue
        seen.add(j.job_id)
        out.append(j)
    return out


def location_ok(candidate: Candidate, job: Job) -> bool:
    if job.work_mode is WorkMode.REMOTE:
        return candidate.open_to_remote
    cities = {candidate.current_city, *candidate.preferred_cities}
    metros = {c.metro for c in cities}
    return any(loc in cities or loc.metro in metros for loc in job.locations)


@dataclass
class RandomPolicy:
    name: str = "random"

    def rank(
        self,
        candidate: Candidate,
        ctx: FeedContext,
        k: int,
        exclude: set[str],
        rng: np.random.Generator,
    ) -> list[Job]:
        return _sample(rng, ctx.jobs, k, exclude)


@dataclass
class PopularityPolicy:
    """Sampled from the most-applied jobs, weight = applications + 1, so new jobs get a look."""

    name: str = "popularity"

    def rank(
        self,
        candidate: Candidate,
        ctx: FeedContext,
        k: int,
        exclude: set[str],
        rng: np.random.Generator,
    ) -> list[Job]:
        ranked = [j for j in ctx.popular if j.job_id not in exclude]
        if not ranked:
            return []
        w = np.array([ctx.apply_counts[j.job_id] + 1.0 for j in ranked])
        scores = np.log(w) + rng.gumbel(size=len(ranked))
        order = np.argsort(-scores, kind="stable")[:k]
        return [ranked[i] for i in order]


@dataclass
class RoleMatchPolicy:
    """Same role family; location-compatible first; newest first; epsilon exploration."""

    name: str = "role_match_v0"
    epsilon: float = 0.1

    def rank(
        self,
        candidate: Candidate,
        ctx: FeedContext,
        k: int,
        exclude: set[str],
        rng: np.random.Generator,
    ) -> list[Job]:
        ok: list[Job] = []
        other: list[Job] = []
        for j in ctx.by_role.get(candidate.role_family, ()):  # newest first
            if j.job_id in exclude:
                continue
            if location_ok(candidate, j):
                ok.append(j)
                if len(ok) == k:
                    break
            elif len(other) < k:
                other.append(j)
        out = (ok + other)[:k]
        n_explore = int(rng.binomial(k, self.epsilon))
        if n_explore or len(out) < k:
            keep = out[: k - max(n_explore, k - len(out))]
            taken = exclude | {j.job_id for j in keep}
            out = keep + _sample(rng, ctx.jobs, k - len(keep), taken)
        return out


DEFAULT_ARMS: dict[str, float] = {"role_match_v0": 0.8, "random": 0.1, "popularity": 0.1}


def make_policies() -> dict[str, Policy]:
    policies: list[Policy] = [RoleMatchPolicy(), RandomPolicy(), PopularityPolicy()]
    return {p.name: p for p in policies}
