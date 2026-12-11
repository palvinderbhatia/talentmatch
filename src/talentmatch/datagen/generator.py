"""Synthetic companies, recruiters, jobs and candidates with latent ground truth.

Pipeline for each entity: sample the latent truth from the market priors, then render the
observed record from it with realistic noise, then validate it against the domain schema.

Reproducibility
---------------
Every entity draws from its own random stream, ``default_rng([seed, kind, index])``.
So candidate 17 is identical whether we generate 1K or 100K candidates, or 10 or 20K jobs,
and generation could be split across processes without changing a byte. Changing the
seed, the priors or this code changes the output; the manifest records all three.

Noise model (observed vs true)
------------------------------
* Candidates list a true skill with probability ``0.55 + 0.4·level``, so weak skills go
  unlisted more often. Some add skills they don't really have (true level 0).
* Stated proficiency is the true level plus noise and a slight upward bias.
* Experience is reported rounded to half a year.
* Jobs post an experience band slightly narrower than they'd accept, and a pay band
  (when disclosed at all) below their true budget.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

import numpy as np
from faker import Faker

from talentmatch.datagen.latent import (
    CandidateLatent,
    CompanyLatent,
    JobLatent,
    SkillLevel,
    SkillWeight,
)
from talentmatch.datagen.priors import MarketPriors
from talentmatch.schemas.entities import (
    Candidate,
    CandidatePII,
    Company,
    Education,
    Job,
    Recruiter,
    SkillClaim,
    SkillRequirement,
)
from talentmatch.schemas.enums import (
    City,
    CompanySize,
    CompanyType,
    EducationLevel,
    Industry,
    JobStatus,
    NoticePeriod,
    Proficiency,
    RoleFamily,
    Seniority,
    WorkMode,
)
from talentmatch.taxonomy import Taxonomy

# Stream ids for per-entity random generators. Never renumber: it would change every dataset.
STREAM_COMPANY, STREAM_JOB, STREAM_CANDIDATE, STREAM_PII = 1, 2, 3, 4

SCALES: dict[str, tuple[int, int, int]] = {  # companies, jobs, candidates
    "tiny": (20, 150, 600),
    "small": (200, 2_000, 10_000),
    "laptop": (2_000, 20_000, 100_000),  # requirements §4.2
}

ROLE_TITLES: dict[RoleFamily, str] = {
    RoleFamily.BACKEND: "Backend Engineer",
    RoleFamily.FRONTEND: "Frontend Engineer",
    RoleFamily.FULLSTACK: "Full Stack Developer",
    RoleFamily.MOBILE: "Mobile Developer",
    RoleFamily.DATA_ENGINEER: "Data Engineer",
    RoleFamily.DATA_SCIENTIST: "Data Scientist",
    RoleFamily.DATA_ANALYST: "Data Analyst",
    RoleFamily.ML_ENGINEER: "ML Engineer",
    RoleFamily.DEVOPS_SRE: "DevOps Engineer",
    RoleFamily.CLOUD_PLATFORM: "Cloud Engineer",
    RoleFamily.QA_SDET: "QA Engineer",
    RoleFamily.SECURITY: "Security Engineer",
    RoleFamily.PRODUCT_MANAGER: "Product Manager",
}
SENIORITY_PREFIX: dict[Seniority, str] = {
    Seniority.INTERN: "Intern -",
    Seniority.FRESHER: "Associate",
    Seniority.JUNIOR: "",
    Seniority.MID: "",
    Seniority.SENIOR: "Senior",
    Seniority.LEAD: "Lead",
}
_SIZE_RANK = {s: i for i, s in enumerate(CompanySize)}
_SENIORITY_RANK = {s: i for i, s in enumerate(Seniority)}
_NAME_HEADS = (
    "Zen",
    "Nim",
    "Vex",
    "Ora",
    "Kai",
    "Lum",
    "Tav",
    "Qor",
    "Sol",
    "Arv",
    "Ish",
    "Veda",
    "Nov",
    "Pra",
    "Rho",
    "Tru",
    "Avy",
    "Mir",
    "Dhi",
    "Sav",
    "Cyr",
    "Opt",
    "Hel",
    "Jiv",
)
_NAME_TAILS = (
    "ora",
    "ix",
    "ent",
    "yta",
    "ana",
    "iq",
    "elo",
    "ara",
    "ivo",
    "ux",
    "esh",
    "onic",
    "ika",
    "ast",
    "erra",
    "ova",
    "yn",
    "alis",
)
_NAME_SUFFIX = (
    "Technologies",
    "Labs",
    "Systems",
    "Software",
    "Solutions",
    "Analytics",
    "Digital",
    "Tech",
    "Networks",
    "Data",
    "Cloud",
    "AI",
)


# ----------------------------------------------------------------------------- config
@dataclass(frozen=True, slots=True)
class GenConfig:
    seed: int = 42
    n_companies: int = SCALES["tiny"][0]
    n_jobs: int = SCALES["tiny"][1]
    n_candidates: int = SCALES["tiny"][2]
    as_of: datetime = datetime(2026, 12, 1, tzinfo=UTC)  # "today" in the synthetic world

    @classmethod
    def for_scale(cls, scale: str, seed: int = 42) -> GenConfig:
        if scale not in SCALES:
            raise ValueError(f"unknown scale {scale!r}; choose from {sorted(SCALES)}")
        n_comp, n_jobs, n_cand = SCALES[scale]
        return cls(seed=seed, n_companies=n_comp, n_jobs=n_jobs, n_candidates=n_cand)

    def __post_init__(self) -> None:
        if min(self.n_companies, self.n_jobs, self.n_candidates) < 1:
            raise ValueError("all counts must be >= 1")
        if self.as_of.tzinfo is None:
            raise ValueError("as_of must be timezone-aware")


@dataclass
class World:
    """Everything one generation run produces."""

    config: GenConfig
    companies: list[Company] = field(default_factory=list)
    company_latents: list[CompanyLatent] = field(default_factory=list)
    recruiters: list[Recruiter] = field(default_factory=list)
    jobs: list[Job] = field(default_factory=list)
    job_latents: list[JobLatent] = field(default_factory=list)
    candidates: list[Candidate] = field(default_factory=list)
    candidate_latents: list[CandidateLatent] = field(default_factory=list)
    candidate_pii: list[CandidatePII] = field(default_factory=list)


# ----------------------------------------------------------------------------- helpers
def entity_id(prefix: str, index: int) -> str:
    return f"{prefix}_{index:06d}"


def _choice[K](rng: np.random.Generator, weights: Mapping[K, float]) -> K:
    keys = list(weights)
    p = np.fromiter(weights.values(), dtype=float, count=len(keys))
    return keys[int(rng.choice(len(keys), p=p / p.sum()))]


def _top_k(rng: np.random.Generator, weights: Mapping[str, float], k: int) -> list[str]:
    """Weighted sampling of k distinct keys (Gumbel top-k: one vectorized pass)."""
    keys = [key for key, w in weights.items() if w > 0]
    if not keys or k <= 0:
        return []
    w = np.array([weights[key] for key in keys])
    scores = np.log(w) + rng.gumbel(size=len(keys))
    order = np.argsort(-scores, kind="stable")[: min(k, len(keys))]
    return [keys[i] for i in order]


def _round_half(x: float) -> float:
    return round(x * 2) / 2


MAX_LPA = 300.0  # cap on any generated pay; the schema allows up to 500


def _lpa(x: float, floor: float) -> float:
    return min(MAX_LPA, max(floor, round(x, 1)))


def title_for(role: RoleFamily, seniority: Seniority) -> str:
    return f"{SENIORITY_PREFIX[seniority]} {ROLE_TITLES[role]}".strip()


# ----------------------------------------------------------------------------- generator
class Generator:
    def __init__(self, priors: MarketPriors, taxonomy: Taxonomy, config: GenConfig) -> None:
        priors.check_against(taxonomy)
        self.priors = priors
        self.manual = priors.manual
        self.taxonomy = taxonomy
        self.config = config
        cand_s, job_s = self.manual.skill_sampling["candidate"], self.manual.skill_sampling["job"]
        self._cand_skill_w = {
            r: self._skill_weights(r, cand_s.alpha, cand_s.beta) for r in RoleFamily
        }
        self._job_skill_w = {r: self._skill_weights(r, job_s.alpha, job_s.beta) for r in RoleFamily}
        # Within-company-type pay spread: total survey spread minus what company type explains.
        types = self.manual.company_types
        mean_log = sum(t.share * math.log(t.pay_multiplier) for t in types.values())
        var_type = sum(
            t.share * (math.log(t.pay_multiplier) - mean_log) ** 2 for t in types.values()
        )
        self._pay_sigma = math.sqrt(max(priors.ctc.sigma**2 - var_type, 0.05))

    def _rng(self, stream: int, index: int) -> np.random.Generator:
        return np.random.default_rng([self.config.seed, stream, index])

    def _skill_weights(self, role: RoleFamily, alpha: float, beta: float) -> dict[str, float]:
        """P(skill | role), tilted toward skills typical of the role (lift^alpha) and
        sharpened (^beta) so a few core skills dominate a long tail."""
        return {
            s: (p * min(self.priors.skill_lift(role, s), 3.0) ** alpha) ** beta
            for s, p in self.priors.skill_probs[role].items()
        }

    # ------------------------------------------------------------------ companies
    def company(self, index: int) -> tuple[Company, CompanyLatent, list[Recruiter]]:
        rng = self._rng(STREAM_COMPANY, index)
        shares = {t: p.share for t, p in self.manual.company_types.items()}
        ctype: CompanyType = _choice(rng, shares)
        tp = self.manual.company_types[ctype]
        size: CompanySize = _choice(rng, tp.size)
        industry: Industry = _choice(rng, tp.industry)
        name = (
            f"{_NAME_HEADS[rng.integers(len(_NAME_HEADS))]}"
            f"{_NAME_TAILS[rng.integers(len(_NAME_TAILS))]} "
            f"{_NAME_SUFFIX[rng.integers(len(_NAME_SUFFIX))]}"
        )
        cid = entity_id("comp", index)
        company = Company(
            company_id=cid,
            name=name,
            company_type=ctype,
            size=size,
            industry=industry,
            hq_city=_choice(rng, self.manual.city_weights),
        )
        latent = CompanyLatent(
            company_id=cid,
            brand=round(tp.brand + 0.15 * (_SIZE_RANK[size] - 2) + rng.normal(0, 0.4), 4),
            pay_multiplier=round(tp.pay_multiplier * math.exp(rng.normal(0, 0.1)), 4),
        )
        n_rec = 1 + int(rng.poisson(0.5 + _SIZE_RANK[size]))
        recruiters = [
            Recruiter(recruiter_id=f"rec_{index:06d}{r:02d}", company_id=cid) for r in range(n_rec)
        ]
        return company, latent, recruiters

    # ------------------------------------------------------------------ jobs
    def job(
        self,
        index: int,
        companies: Sequence[Company],
        company_latents: Sequence[CompanyLatent],
        recruiters_by_company: Mapping[str, Sequence[Recruiter]],
        company_weights: np.ndarray,
    ) -> tuple[Job, JobLatent]:
        rng = self._rng(STREAM_JOB, index)
        ci = int(rng.choice(len(companies), p=company_weights))
        company, comp_latent = companies[ci], company_latents[ci]
        recs = recruiters_by_company[company.company_id]
        recruiter = recs[int(rng.integers(len(recs)))]

        role: RoleFamily = _choice(rng, self.priors.role_weights)
        seniority: Seniority = _choice(rng, self.manual.job_seniority)
        band_lo, band_hi = seniority.experience_band
        min_exp = max(0.0, _round_half(band_lo + rng.uniform(-0.5, 0.5)))
        max_exp = _round_half(max(min_exp + 1.0, min(band_hi, band_lo + 6) + rng.uniform(-1, 1)))
        # True band: recruiters stretch a little in both directions.
        true_min = max(0.0, round(min_exp - rng.uniform(0, 1.0), 2))
        true_max = round(max_exp + rng.uniform(0, 2.0), 2)

        n_req = int(np.clip(rng.normal(5, 1.3), 2, 8))
        n_nice = int(np.clip(rng.normal(2.5, 1.5), 0, 5))
        picked = _top_k(rng, self._job_skill_w[role], n_req + n_nice)
        req_ids, nice_ids = picked[:n_req], picked[n_req:]
        latent_skills = [
            SkillWeight(skill_id=s, weight=round(rng.uniform(0.6, 1.0), 3), required=True)
            for s in req_ids
        ] + [
            SkillWeight(skill_id=s, weight=round(rng.uniform(0.15, 0.45), 3), required=False)
            for s in nice_ids
        ]
        required = [
            SkillRequirement(
                skill_id=s,
                min_years=(
                    _round_half(max(1.0, min_exp * rng.uniform(0.5, 1.0)))
                    if min_exp >= 2 and rng.random() < 0.25
                    else None
                ),
            )
            for s in req_ids
        ]

        mid_exp = (min_exp + max_exp) / 2
        floor = self.manual.min_ctc_lpa
        budget = (
            self.priors.ctc.median_lpa(mid_exp, role)
            * comp_latent.pay_multiplier
            * math.exp(rng.normal(0.15, 0.15))
        )
        budget = _lpa(budget, floor + 1.0)
        disclosed = rng.random() < 0.55  # many Indian JDs say "not disclosed"
        min_ctc = max_ctc = None
        if disclosed:
            max_ctc = _lpa(budget * rng.uniform(0.85, 1.0), floor)
            min_ctc = _lpa(min(max_ctc, budget * rng.uniform(0.55, 0.75)), floor)

        work_mode: WorkMode = _choice(rng, self.manual.job_work_mode)
        locations: list[City] = []
        if work_mode is not WorkMode.REMOTE or rng.random() < 0.3:
            locations = [company.hq_city]
            if rng.random() < 0.3:
                extra = _top_k(rng, {c.value: w for c, w in self.manual.city_weights.items()}, 2)
                locations += [City(c) for c in extra if City(c) not in locations][:2]

        max_notice = None
        if rng.random() < 0.45:
            junior = _SENIORITY_RANK[seniority] <= _SENIORITY_RANK[Seniority.JUNIOR]
            max_notice = (
                NoticePeriod.DAYS_30
                if junior
                else _choice(
                    rng,
                    {
                        NoticePeriod.DAYS_30: 0.4,
                        NoticePeriod.DAYS_60: 0.4,
                        NoticePeriod.DAYS_90: 0.2,
                    },
                )
            )

        posted_at = self.config.as_of - timedelta(minutes=int(rng.integers(0, 45 * 24 * 60)))
        expires_at = posted_at + timedelta(days=30)
        jid = entity_id("job", index)
        job = Job(
            job_id=jid,
            company_id=company.company_id,
            recruiter_id=recruiter.recruiter_id,
            title=title_for(role, seniority),
            role_family=role,
            seniority=seniority,
            required_skills=required,
            nice_to_have_skills=[SkillRequirement(skill_id=s) for s in nice_ids],
            min_experience_years=min_exp,
            max_experience_years=max_exp,
            min_ctc_lpa=min_ctc,
            max_ctc_lpa=max_ctc,
            locations=locations,
            work_mode=work_mode,
            openings=min(int(rng.geometric(0.6)), 50),
            max_notice_period=max_notice,
            status=JobStatus.OPEN if expires_at > self.config.as_of else JobStatus.CLOSED,
            posted_at=posted_at,
            expires_at=expires_at,
        )
        latent = JobLatent(
            job_id=jid,
            skills=latent_skills,
            true_min_experience_years=true_min,
            true_max_experience_years=true_max,
            budget_max_lpa=budget,
            attractiveness=round(comp_latent.brand + rng.normal(0, 0.3), 4),
            selectivity=round(0.3 * comp_latent.brand + rng.normal(0, 0.5), 4),
        )
        return job, latent

    # ------------------------------------------------------------------ candidates
    def _experience(self, rng: np.random.Generator) -> float:
        """Seniority from the manual mix; years within the band from the survey's curve
        (rejection sampling: the survey has ample mass in every band)."""
        seniority: Seniority = _choice(rng, self.manual.candidate_seniority)
        lo, hi = seniority.experience_band
        if seniority is Seniority.FRESHER:
            return round(rng.uniform(lo, hi - 0.01), 2)
        q = self.priors.experience_quantiles
        for _ in range(100):
            pos = rng.random() * (len(q) - 1)
            i = int(pos)
            j = min(i + 1, len(q) - 1)
            years = q[i] + (q[j] - q[i]) * (pos - i) + rng.uniform(-0.5, 0.5)
            if lo <= years < hi:
                return round(years, 2)
        return round(rng.uniform(lo, hi - 0.01), 2)

    def candidate(self, index: int) -> tuple[Candidate, CandidateLatent]:
        rng = self._rng(STREAM_CANDIDATE, index)
        cid = entity_id("cand", index)
        role: RoleFamily = _choice(rng, self.priors.role_weights)
        years = self._experience(rng)
        seniority = Seniority.from_years(years)
        ability = float(rng.normal())

        # true skills: count grows with experience; a few cross-role skills
        n_skills = int(np.clip(rng.normal(5 + 0.45 * min(years, 12), 1.5), 3, 16))
        skill_ids = _top_k(rng, self._cand_skill_w[role], n_skills)
        if rng.random() < 0.3:
            other: RoleFamily = _choice(rng, self.priors.role_weights)
            for s in _top_k(rng, self._cand_skill_w[other], 2):
                if s not in skill_ids:
                    skill_ids.append(s)
        base = 0.3 + 0.12 * math.log1p(years) + 0.08 * ability
        levels = {
            s: float(np.clip(base + 0.12 * (rank < 3) + rng.normal(0, 0.15), 0.05, 1.0))
            for rank, s in enumerate(skill_ids)
        }

        # observed claims: weak skills go unlisted more; some puffery
        claimed = [s for s in skill_ids if rng.random() < 0.55 + 0.4 * levels[s]]
        if not claimed:
            claimed = [max(levels, key=lambda s: levels[s])]
        if rng.random() < 0.3:
            extra = [
                s for s in _top_k(rng, self._cand_skill_w[role], n_skills + 3) if s not in levels
            ][: int(rng.integers(1, 3))]
            claimed += extra
        claims = []
        for s in claimed:
            true_level = levels.get(s, 0.0)
            proficiency = None
            if rng.random() < 0.6:
                stated = true_level + 0.08 + rng.normal(0, 0.12)
                proficiency = (
                    Proficiency.EXPERT
                    if stated > 0.8
                    else Proficiency.ADVANCED
                    if stated > 0.6
                    else Proficiency.INTERMEDIATE
                    if stated > 0.35
                    else Proficiency.BEGINNER
                )
            skill_years = None
            if years >= 1 and rng.random() < 0.5:
                skill_years = _round_half(max(0.5, years * rng.uniform(0.3, 1.0)))
            claims.append(SkillClaim(skill_id=s, years=skill_years, proficiency=proficiency))

        # pay
        floor = self.manual.min_ctc_lpa
        types = self.manual.company_types
        employed = years >= 1 or rng.random() < 0.3
        current_type: CompanyType | None = (
            _choice(rng, {t: p.share for t, p in types.items()}) if employed else None
        )
        median = self.priors.ctc.median_lpa(years, role)
        current_ctc = None
        if current_type is not None:
            log_pay = (
                math.log(median * types[current_type].pay_multiplier)
                + 0.3 * self._pay_sigma * ability
                + rng.normal(0, self._pay_sigma * math.sqrt(1 - 0.09))
            )
            cap = self.manual.ctc_valid_range_lpa[1] * 1.5
            current_ctc = _lpa(math.exp(np.clip(log_pay, math.log(floor), math.log(cap))), floor)
            hike = math.exp(
                rng.normal(self.manual.switch_hike_log_mean, self.manual.switch_hike_log_sd)
            )
            expected = _lpa(current_ctc * hike, floor)
        else:
            expected = _lpa(median * math.exp(rng.normal(0, 0.2)), floor)
        min_acceptable = _lpa(expected * rng.uniform(0.8, 0.97), floor)

        # location and preferences
        city: City = _choice(rng, self.manual.city_weights)
        n_pref = int(rng.choice(3, p=[0.45, 0.35, 0.2]))
        others = {c: w for c, w in self.manual.city_weights.items() if c is not city}
        picks = _top_k(rng, {c.value: w for c, w in others.items()}, n_pref)
        preferred = [city, *(City(c) for c in picks)]
        open_remote = bool(rng.random() < self.manual.candidate_open_to_remote)
        pref_types = [
            CompanyType(t)
            for t in _top_k(
                rng,
                {
                    CompanyType.PRODUCT.value: 0.3,
                    CompanyType.GCC.value: 0.25,
                    CompanyType.STARTUP.value: 0.2,
                    CompanyType.MNC.value: 0.15,
                    CompanyType.SERVICE.value: 0.1,
                },
                int(rng.integers(1, 3)),
            )
        ]

        # notice period, education, activity
        notice: NoticePeriod = (
            NoticePeriod.IMMEDIATE
            if current_type is None
            else _choice(rng, self.manual.notice_period[seniority])
        )
        level: EducationLevel = _choice(rng, self.priors.education_weights)
        grad_year = self.config.as_of.year - int(years) - int(rng.integers(0, 2))
        education = [
            Education(
                level=level,
                field_of_study=_choice(rng, self.manual.education_fields),
                graduation_year=max(1975, min(grad_year, self.config.as_of.year)),
            )
        ]
        activity = float(math.exp(rng.normal(0.5, 0.8)))  # sessions/week, long-tailed
        created_at = self.config.as_of - timedelta(days=float(rng.uniform(1, 3 * 365)))
        idle_days = float(rng.exponential(7.0 / activity))
        last_active = max(created_at, self.config.as_of - timedelta(days=min(idle_days, 365)))

        candidate = Candidate(
            candidate_id=cid,
            headline=title_for(role, seniority),
            role_family=role,
            total_experience_years=_round_half(years),
            skills=claims,
            current_city=city,
            preferred_cities=preferred,
            open_to_remote=open_remote,
            current_ctc_lpa=current_ctc,
            expected_ctc_lpa=expected,
            notice_period=notice,
            education=education,
            created_at=created_at,
            last_active_at=last_active,
        )
        latent = CandidateLatent(
            candidate_id=cid,
            role_family=role,
            true_experience_years=years,
            ability=round(ability, 4),
            skills=[SkillLevel(skill_id=s, level=round(v, 4)) for s, v in levels.items()],
            current_company_type=current_type,
            preferred_cities=preferred,
            open_to_remote=open_remote,
            min_acceptable_ctc_lpa=min_acceptable,
            preferred_company_types=pref_types,
            activity_rate=round(activity, 4),
            responsiveness=round(float(rng.beta(2, 2)), 4),
            seeking_intent=round(float(rng.beta(1.5, 2.5)), 4),
        )
        return candidate, latent

    def candidate_pii(self, index: int) -> CandidatePII:
        """Fake personal data, kept apart from the candidate record. Emails use the reserved
        ``example.com`` domain and phones are left empty, so nothing can reach a real person."""
        fake = Faker("en_IN")
        fake.seed_instance(int(self._rng(STREAM_PII, index).integers(2**32)))
        name = fake.name()
        slug = re.sub(r"[^a-z]+", ".", name.lower()).strip(".") or "user"
        return CandidatePII(
            candidate_id=entity_id("cand", index),
            full_name=name,
            email=f"{slug}.{index}@example.com",
        )

    # ------------------------------------------------------------------ world
    def iter_candidates(self) -> Iterator[tuple[Candidate, CandidateLatent, CandidatePII]]:
        for i in range(1, self.config.n_candidates + 1):
            c, cl = self.candidate(i)
            yield c, cl, self.candidate_pii(i)

    def generate(self) -> World:
        cfg = self.config
        world = World(config=cfg)
        recruiters_by_company: dict[str, list[Recruiter]] = {}
        for i in range(1, cfg.n_companies + 1):
            company, latent, recs = self.company(i)
            world.companies.append(company)
            world.company_latents.append(latent)
            world.recruiters.extend(recs)
            recruiters_by_company[company.company_id] = recs

        # Bigger companies and services firms post more jobs.
        w = np.array(
            [
                self.manual.company_types[c.company_type].jobs_per_company
                * (1 + _SIZE_RANK[c.size]) ** 0.7
                for c in world.companies
            ]
        )
        company_weights = w / w.sum()
        for i in range(1, cfg.n_jobs + 1):
            job, jl = self.job(
                i, world.companies, world.company_latents, recruiters_by_company, company_weights
            )
            world.jobs.append(job)
            world.job_latents.append(jl)

        for c, cl, pii in self.iter_candidates():
            world.candidates.append(c)
            world.candidate_latents.append(cl)
            world.candidate_pii.append(pii)
        return world
