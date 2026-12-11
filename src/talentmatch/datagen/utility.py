"""Ground-truth utilities: how much a candidate wants a job, and a recruiter a candidate.

These are the hidden scores the behaviour simulator turns into clicks, applications and
recruiter decisions, and that offline evaluation measures rankings against (oracle NDCG).

* ``U_cand(c, j)``: skill fit + pay uplift + location + company appeal + preferences.
* ``U_rec(j, c)``: required-skill fit + experience fit + notice period + ability - bar.

Both are on a logit scale: ``sigmoid(U)`` is a probability-like score, and 0 is a
coin-flip. Each pair gets its own idiosyncratic noise (taste the features can't explain),
derived from a hash of the ids so it is the same every time and needs no storage.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping
from dataclasses import dataclass, field

from talentmatch.datagen.latent import CandidateLatent, JobLatent
from talentmatch.schemas.entities import Candidate, Company, Job
from talentmatch.schemas.enums import Seniority, WorkMode

RELATED_CREDIT = 0.5  # a related skill counts for half (React for a Vue.js requirement)
_SENIORITY_RANK = {s: i for i, s in enumerate(Seniority)}


def sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def pair_noise(seed: int, a: str, b: str, salt: str) -> float:
    """Standard normal draw that depends only on ``(seed, a, b, salt)``.

    Hash-based so any pair can be scored in any order, in parallel, without storing an
    N×M noise matrix.
    """
    digest = hashlib.blake2b(f"{seed}|{a}|{b}|{salt}".encode(), digest_size=16).digest()
    u1 = (int.from_bytes(digest[:8], "big") + 1) / (2**64 + 1)  # (0, 1), never 0
    u2 = int.from_bytes(digest[8:], "big") / 2**64
    return math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)


@dataclass(frozen=True, slots=True)
class CandidateWeights:
    skill_fit: float = 2.5
    pay: float = 1.5
    location: float = 1.5
    brand: float = 0.4
    company_type: float = 0.3
    seniority_gap: float = 0.6
    noise: float = 0.6
    bias: float = -2.3


@dataclass(frozen=True, slots=True)
class RecruiterWeights:
    required_fit: float = 4.0
    nice_fit: float = 0.8
    experience: float = 1.5
    notice: float = 0.4
    ability: float = 0.4
    noise: float = 0.5
    bias: float = -2.2


def skill_fit(
    levels: Mapping[str, float],
    job: JobLatent,
    related: Mapping[str, frozenset[str]],
    *,
    required: bool | None = None,
) -> float:
    """Importance-weighted proficiency over the job's skills, in [0, 1].

    A missing skill earns partial credit from the candidate's best related skill.
    ``required`` restricts the sum to required (True) or nice-to-have (False) skills.
    """
    num = den = 0.0
    for s in job.skills:
        if required is not None and s.required is not required:
            continue
        level = levels.get(s.skill_id, 0.0)
        if level == 0.0:
            level = RELATED_CREDIT * max(
                (levels.get(r, 0.0) for r in related.get(s.skill_id, ())), default=0.0
            )
        num += s.weight * level
        den += s.weight
    return num / den if den else 0.0


def experience_fit(years: float, lo: float, hi: float) -> float:
    """0 inside the band; negative outside. Under-qualified hurts more than over-qualified."""
    if years < lo:
        return -(lo - years) / max(lo, 1.0)
    if years > hi:
        return -0.3 * (years - hi) / max(hi, 1.0)
    return 0.0


def location_fit(c: Candidate, cl: CandidateLatent, job: Job) -> float:
    """1 = works for them, 0.6 = same metro area, 0 = they won't move."""
    if job.work_mode is WorkMode.REMOTE:
        return 1.0 if cl.open_to_remote else 0.4
    cities = set(cl.preferred_cities) | {c.current_city}
    if cities & set(job.locations):
        return 1.0
    metros = {x.metro for x in cities}
    if any(loc.metro in metros for loc in job.locations):
        return 0.6
    return 0.0


@dataclass
class Oracle:
    """Scores any (candidate, job) pair against the latent ground truth."""

    seed: int
    candidates: Mapping[str, Candidate]
    candidate_latents: Mapping[str, CandidateLatent]
    jobs: Mapping[str, Job]
    job_latents: Mapping[str, JobLatent]
    companies: Mapping[str, Company]
    related: Mapping[str, frozenset[str]]
    cand_w: CandidateWeights = field(default_factory=CandidateWeights)
    rec_w: RecruiterWeights = field(default_factory=RecruiterWeights)
    _levels: dict[str, dict[str, float]] = field(default_factory=dict, repr=False)

    def _skill_levels(self, candidate_id: str) -> dict[str, float]:
        levels = self._levels.get(candidate_id)
        if levels is None:
            levels = self.candidate_latents[candidate_id].skill_levels()
            self._levels[candidate_id] = levels
        return levels

    def candidate_utility(self, candidate_id: str, job_id: str, *, noise: bool = True) -> float:
        """``U_cand``: how much the candidate would want this job if they examined it."""
        c, cl = self.candidates[candidate_id], self.candidate_latents[candidate_id]
        j, jl = self.jobs[job_id], self.job_latents[job_id]
        w = self.cand_w
        fit = skill_fit(self._skill_levels(candidate_id), jl, self.related)
        pay = max(-1.0, min(1.0, math.log(jl.budget_max_lpa / cl.min_acceptable_ctc_lpa)))
        cand_rank = _SENIORITY_RANK[Seniority.from_years(cl.true_experience_years)]
        gap = abs(cand_rank - _SENIORITY_RANK[j.seniority])
        company_type = self.companies[j.company_id].company_type
        type_match = 1.0 if company_type in cl.preferred_company_types else 0.0
        u = (
            w.bias
            + w.skill_fit * fit
            + w.pay * pay
            + w.location * location_fit(c, cl, j)
            + w.brand * jl.attractiveness
            + w.company_type * type_match
            - w.seniority_gap * max(0, gap - 1)
        )
        if noise:
            u += w.noise * pair_noise(self.seed, candidate_id, job_id, "cand")
        return u

    def recruiter_utility(self, job_id: str, candidate_id: str, *, noise: bool = True) -> float:
        """``U_rec``: how much the recruiter would want this candidate for this job."""
        c, cl = self.candidates[candidate_id], self.candidate_latents[candidate_id]
        j, jl = self.jobs[job_id], self.job_latents[job_id]
        w = self.rec_w
        levels = self._skill_levels(candidate_id)
        req = skill_fit(levels, jl, self.related, required=True)
        nice = skill_fit(levels, jl, self.related, required=False)
        exp = experience_fit(
            cl.true_experience_years, jl.true_min_experience_years, jl.true_max_experience_years
        )
        notice = 0.0
        if j.max_notice_period is not None and c.notice_period > j.max_notice_period:
            notice = -(c.notice_period - j.max_notice_period) / 30.0
        u = (
            w.bias
            + w.required_fit * req
            + w.nice_fit * nice
            + w.experience * exp
            + w.notice * notice
            + w.ability * cl.ability
            - jl.selectivity
        )
        if noise:
            u += w.noise * pair_noise(self.seed, job_id, candidate_id, "rec")
        return u

    def match_probability(self, candidate_id: str, job_id: str) -> float:
        """Two-sided relevance: both sides must want it. Used for reciprocal oracle metrics."""
        return sigmoid(self.candidate_utility(candidate_id, job_id)) * sigmoid(
            self.recruiter_utility(job_id, candidate_id)
        )


def related_index(related_pairs: Mapping[str, list[str]]) -> dict[str, frozenset[str]]:
    """Symmetric related-skill index from the taxonomy's one-directional ``related`` lists."""
    out: dict[str, set[str]] = {}
    for a, rs in related_pairs.items():
        for b in rs:
            out.setdefault(a, set()).add(b)
            out.setdefault(b, set()).add(a)
    return {k: frozenset(v) for k, v in out.items()}
