"""Market priors: the distributions the synthetic generator samples from.

Two inputs are merged into one artifact, ``data/priors/market_priors.json``:

* **Fitted** from the Stack Overflow survey, India subset (:func:`fit_priors`): role mix,
  experience, skills by role and the pay curve.
* **Assumed** in ``data/priors/manual.yaml``: what the survey doesn't measure (cities,
  notice periods, company types) or measures with a bias for this market.

The JSON is committed so the generator runs without the 120 MB survey file. It contains
only aggregate statistics; as a derivative of an ODbL database it is itself ODbL-licensed
(see ``data/SOURCES.md``).

Statistical choices (worth explaining in an interview):

* **Hierarchical shrinkage.** Some roles have few respondents (security: 5, product
  manager: 2). Per-role skill frequencies are pulled toward their role *group* (web, data,
  infra, ...), and each group toward the India-wide value, with weight ``k / (n + k)`` at
  each level. Small roles borrow strength from similar roles rather than from the
  full-stack developers who dominate the survey. Pay offsets shrink toward zero the same way.
* **Lift.** ``skill_lift`` = P(skill | role) / P(skill). Job postings favour high-lift
  skills, so a security job asks for Burp Suite rather than the HTML every developer knows.
* **Robust pay fit.** Self-reported pay contains typos (₹0, ₹10¹²). We drop values outside a
  plausible range, fit ``log(LPA) = a + b·log1p(years)`` by least squares, drop residuals
  beyond 2.5 sigma and refit once.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Annotated, Any, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from talentmatch.paths import DATA_DIR
from talentmatch.schemas.enums import (
    City,
    CompanySize,
    CompanyType,
    EducationLevel,
    Industry,
    NoticePeriod,
    RoleFamily,
    Seniority,
    WorkMode,
)
from talentmatch.sources import stackoverflow as so
from talentmatch.taxonomy import SkillMatcher, Taxonomy, load_matcher, load_taxonomy

PRIORS_DIR = DATA_DIR / "priors"
MANUAL_PRIORS_PATH = PRIORS_DIR / "manual.yaml"
MARKET_PRIORS_PATH = PRIORS_DIR / "market_priors.json"

Prob = Annotated[float, Field(ge=0, le=1)]
EXPERIENCE_QUANTILES = 20  # store the 0th, 5th, ..., 100th percentiles


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


def _normalized(weights: Mapping[str, float]) -> dict[str, float]:
    total = sum(weights.values())
    if total <= 0:
        raise ValueError("weights must have a positive sum")
    return {k: v / total for k, v in weights.items()}


def _check_distribution(name: str, weights: Mapping[Any, float]) -> None:
    if any(v < 0 for v in weights.values()):
        raise ValueError(f"{name}: negative weight")
    if not math.isclose(sum(weights.values()), 1.0, abs_tol=1e-4):
        raise ValueError(f"{name}: weights sum to {sum(weights.values())}, expected 1")


# ----------------------------------------------------------------------------- manual
class CompanyTypePrior(_Model):
    share: Prob
    size: dict[CompanySize, Prob]
    industry: dict[Industry, Prob]
    pay_multiplier: Annotated[float, Field(gt=0, le=3)]
    brand: float  # latent attractiveness, z-score scale
    jobs_per_company: Annotated[float, Field(gt=0)]


class SkillSampling(_Model):
    alpha: Annotated[float, Field(ge=0)]  # tilt toward high-lift skills
    beta: Annotated[float, Field(gt=0)]  # sharpness


class ManualPriors(_Model):
    """Hand-set assumptions. Loaded from ``manual.yaml``; validated strictly."""

    version: str
    role_mix_blend: Prob
    market_role_mix: dict[RoleFamily, Prob]
    candidate_seniority: dict[Seniority, Prob]
    skill_sampling: dict[str, SkillSampling]
    skill_shrinkage_k: Annotated[float, Field(ge=0)]
    ctc_shrinkage_k: Annotated[float, Field(ge=0)]
    ctc_valid_range_lpa: tuple[float, float]
    min_ctc_lpa: Annotated[float, Field(gt=0)]
    anchor_skills: dict[RoleFamily, dict[str, Prob]]
    survey_roles: dict[str, RoleFamily]
    role_groups: dict[str, list[RoleFamily]]
    survey_tech_overrides: dict[str, list[str]]
    survey_education: dict[str, EducationLevel]
    survey_org_size: dict[str, CompanySize]
    job_work_mode: dict[WorkMode, Prob]
    candidate_open_to_remote: Prob
    city_weights: dict[City, Prob]
    company_types: dict[CompanyType, CompanyTypePrior]
    notice_period: dict[Seniority, dict[NoticePeriod, Prob]]
    job_seniority: dict[Seniority, Prob]
    switch_hike_log_mean: float
    switch_hike_log_sd: Annotated[float, Field(gt=0)]
    education_fields: dict[str, Prob]

    @model_validator(mode="after")
    def _check(self) -> Self:
        _check_distribution("market_role_mix", self.market_role_mix)
        _check_distribution("job_work_mode", self.job_work_mode)
        _check_distribution("city_weights", self.city_weights)
        _check_distribution("job_seniority", self.job_seniority)
        _check_distribution("candidate_seniority", self.candidate_seniority)
        if set(self.skill_sampling) != {"job", "candidate"}:
            raise ValueError("skill_sampling needs exactly 'job' and 'candidate'")
        _check_distribution("education_fields", self.education_fields)
        _check_distribution(
            "company_types.share", {k: v.share for k, v in self.company_types.items()}
        )
        for t, ct in self.company_types.items():
            _check_distribution(f"company_types.{t}.size", ct.size)
            _check_distribution(f"company_types.{t}.industry", ct.industry)
        for s, dist in self.notice_period.items():
            _check_distribution(f"notice_period.{s}", dist)
        if set(self.market_role_mix) != set(RoleFamily):
            raise ValueError("market_role_mix must cover every RoleFamily")
        grouped = [r for roles in self.role_groups.values() for r in roles]
        if sorted(grouped) != sorted(RoleFamily):
            raise ValueError("role_groups must place every RoleFamily in exactly one group")
        lo, hi = self.ctc_valid_range_lpa
        if not 0 < lo < hi:
            raise ValueError("ctc_valid_range_lpa must be (low, high) with 0 < low < high")
        return self

    @classmethod
    def load(cls, path: Path = MANUAL_PRIORS_PATH) -> Self:
        with path.open(encoding="utf-8") as f:
            return cls.model_validate(yaml.safe_load(f))


# ----------------------------------------------------------------------------- fitted
class CtcModel(_Model):
    """``log(CTC in LPA) = intercept + slope·log1p(years) + role_offset[role] + N(0, sigma²)``."""

    intercept: float
    slope: float
    sigma: Annotated[float, Field(gt=0)]
    role_offset: dict[RoleFamily, float]
    n_obs: int

    def median_lpa(self, years: float, role: RoleFamily) -> float:
        return math.exp(
            self.intercept + self.slope * math.log1p(years) + self.role_offset.get(role, 0.0)
        )


class SourceInfo(_Model):
    name: str
    version: str
    license: str
    attribution: str
    sha256: str | None
    n_respondents: int


class MarketPriors(_Model):
    """Everything the generator samples from. The single input to :mod:`generator`."""

    version: str
    source: SourceInfo
    manual_sha256: str
    taxonomy_version: str
    role_weights: dict[RoleFamily, Prob]
    role_counts: dict[RoleFamily, int]  # survey respondents per role, for transparency
    experience_quantiles: list[float]  # years at 0, 5, ..., 100 percent (1-40 years)
    skill_probs: dict[RoleFamily, dict[str, Prob]]  # P(candidate in role has skill)
    skill_base_rate: dict[str, Prob]  # P(skill) across all respondents, for lift
    ctc: CtcModel
    education_weights: dict[EducationLevel, Prob]
    org_size_weights: dict[CompanySize, Prob]
    manual: ManualPriors

    @model_validator(mode="after")
    def _check(self) -> Self:
        _check_distribution("role_weights", self.role_weights)
        _check_distribution("education_weights", self.education_weights)
        _check_distribution("org_size_weights", self.org_size_weights)
        q = self.experience_quantiles
        if len(q) != EXPERIENCE_QUANTILES + 1 or any(b < a for a, b in itertools.pairwise(q)):
            raise ValueError("experience_quantiles must be 21 non-decreasing values")
        if set(self.skill_probs) != set(RoleFamily):
            raise ValueError("skill_probs must cover every RoleFamily")
        return self

    def skill_lift(self, role: RoleFamily, skill_id: str) -> float:
        base = self.skill_base_rate.get(skill_id)
        p = self.skill_probs[role].get(skill_id, 0.0)
        return p / base if base else 3.0  # anchor-only skills: characteristic by definition

    def check_against(self, taxonomy: Taxonomy) -> None:
        """Every skill id must exist in the taxonomy the generator will use."""
        unknown = sorted(
            {s for probs in self.skill_probs.values() for s in probs if s not in taxonomy}
        )
        if unknown:
            raise ValueError(f"priors reference skills missing from the taxonomy: {unknown}")

    # ------------------------------------------------------------------ io
    @classmethod
    def load(cls, path: Path = MARKET_PRIORS_PATH) -> Self:
        return cls.model_validate_json(path.read_text(encoding="utf-8"))

    def save(self, path: Path = MARKET_PRIORS_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = self.model_dump(mode="json")
        path.write_text(
            json.dumps(payload, indent=1, ensure_ascii=False, sort_keys=True) + "\n",
            encoding="utf-8",
        )


# ----------------------------------------------------------------------------- fitting
def _is_working(row: so.SurveyRow) -> bool:
    return row.employment is not None and row.employment.startswith(("Employed", "Independent"))


def map_techs(
    techs: Iterable[str], matcher: SkillMatcher, overrides: Mapping[str, list[str]]
) -> set[str]:
    """Survey technology names -> taxonomy ids. Exact matches only: a wrong fuzzy merge
    would bias every skill statistic, so unmatched names are dropped instead."""
    out: set[str] = set()
    for t in techs:
        if t in overrides:
            out.update(overrides[t])
            continue
        m = matcher.lookup(t, fuzzy=False)
        if m is not None:
            out.add(m.skill_id)
    return out


def _quantiles(values: list[float], n: int) -> list[float]:
    """Linear-interpolated quantiles at 0, 1/n, ..., 1."""
    v = sorted(values)
    out = []
    for i in range(n + 1):
        pos = (len(v) - 1) * i / n
        lo = math.floor(pos)
        hi = min(lo + 1, len(v) - 1)
        out.append(round(v[lo] + (v[hi] - v[lo]) * (pos - lo), 4))
    return out


def _ols(x: list[float], y: list[float]) -> tuple[float, float]:
    mx, my = sum(x) / len(x), sum(y) / len(y)
    sxx = sum((a - mx) ** 2 for a in x)
    if sxx == 0:
        return my, 0.0
    slope = sum((a - mx) * (b - my) for a, b in zip(x, y, strict=True)) / sxx
    return my - slope * mx, slope


def fit_ctc(
    obs: Sequence[tuple[float, float, RoleFamily | None]],
    *,
    shrinkage_k: float,
    trim_sigma: float = 2.5,
) -> CtcModel:
    """Fit the pay curve on ``(years, lpa, role)`` observations (already range-filtered)."""
    if len(obs) < 10:
        raise ValueError(f"need at least 10 pay observations, got {len(obs)}")
    x = [math.log1p(yrs) for yrs, _, _ in obs]
    y = [math.log(lpa) for _, lpa, _ in obs]
    a, b = _ols(x, y)
    resid = [yi - (a + b * xi) for xi, yi in zip(x, y, strict=True)]
    sigma = math.sqrt(sum(r * r for r in resid) / max(len(resid) - 2, 1))
    keep = [i for i, r in enumerate(resid) if abs(r) <= trim_sigma * sigma]
    a, b = _ols([x[i] for i in keep], [y[i] for i in keep])
    resid = [y[i] - (a + b * x[i]) for i in keep]
    sigma = math.sqrt(sum(r * r for r in resid) / max(len(resid) - 2, 1))

    by_role: dict[RoleFamily, list[float]] = defaultdict(list)
    for i, r in zip(keep, resid, strict=True):
        role = obs[i][2]
        if role is not None:
            by_role[role].append(r)
    offsets = {
        role: round(sum(rs) / (len(rs) + shrinkage_k), 4)  # = mean · n/(n+k)
        for role, rs in by_role.items()
    }
    return CtcModel(
        intercept=round(a, 4),
        slope=round(b, 4),
        sigma=max(round(sigma, 4), 1e-3),  # perfectly clean data would give 0
        role_offset={r: offsets.get(r, 0.0) for r in RoleFamily},
        n_obs=len(keep),
    )


def fit_skill_probs(
    rows: Sequence[tuple[RoleFamily | None, set[str]]],
    manual: ManualPriors,
    *,
    min_prob: float = 0.03,
) -> tuple[dict[RoleFamily, dict[str, float]], dict[str, float]]:
    """P(skill | role) with two-level shrinkage (role -> group -> India-wide), then merged
    with the anchor skills. Also returns the India-wide base rate P(skill)."""
    answered = [(role, skills) for role, skills in rows if skills]
    k = manual.skill_shrinkage_k

    def shrink(members: list[set[str]], prior: Mapping[str, float]) -> dict[str, float]:
        counts = Counter(s for skills in members for s in skills)
        n = len(members)
        keys = set(prior) | set(counts)
        return {s: (counts.get(s, 0) + k * prior.get(s, 0.0)) / (n + k) for s in keys}

    overall = Counter(s for _, skills in answered for s in skills)
    base = {s: c / len(answered) for s, c in overall.items()} if answered else {}
    group_of = {r: g for g, roles in manual.role_groups.items() for r in roles}
    group_probs = {
        g: shrink([skills for r, skills in answered if r is not None and group_of[r] == g], base)
        for g in manual.role_groups
    }
    out: dict[RoleFamily, dict[str, float]] = {}
    for role in RoleFamily:
        probs = shrink([skills for r, skills in answered if r is role], group_probs[group_of[role]])
        for s, p in manual.anchor_skills.get(role, {}).items():
            probs[s] = max(probs.get(s, 0.0), p)
        out[role] = {s: round(p, 4) for s, p in sorted(probs.items()) if p >= min_prob}
    base_rate = {s: round(p, 4) for s, p in sorted(base.items()) if p >= 0.005}
    return out, base_rate


def _weights(counter: Counter[str], keys: Iterable[str]) -> dict[str, float]:
    raw = {k: float(counter.get(k, 0)) + 1.0 for k in keys}  # +1 (Laplace) keeps every level
    return {k: round(v, 6) for k, v in _normalized(raw).items()}


def fit_priors(
    rows: list[so.SurveyRow],
    manual: ManualPriors,
    taxonomy: Taxonomy,
    matcher: SkillMatcher,
    *,
    source_sha256: str | None = None,
    manual_sha256: str = "",
) -> MarketPriors:
    role_of = {r: manual.survey_roles.get(r.role or "") for r in rows}

    # role mix: survey share among mapped working respondents, blended with the market mix
    role_counts = Counter(role for r, role in role_of.items() if role and _is_working(r))
    n_roles = sum(role_counts.values())
    survey_share = {r: role_counts.get(r, 0) / n_roles if n_roles else 0.0 for r in RoleFamily}
    blend = manual.role_mix_blend
    role_weights = _normalized(
        {r: (1 - blend) * survey_share[r] + blend * manual.market_role_mix[r] for r in RoleFamily}
    )

    # experience among working respondents (the generator sets the seniority mix)
    exp = [float(r.work_exp) for r in rows if _is_working(r) and r.work_exp is not None]
    exp = [e for e in exp if 1 <= e <= 40]
    if len(exp) < 20:
        raise ValueError(f"need at least 20 experience answers, got {len(exp)}")

    # skills
    skill_rows = [
        (role_of[r], map_techs(r.techs, matcher, manual.survey_tech_overrides)) for r in rows
    ]
    skill_probs, skill_base_rate = fit_skill_probs(skill_rows, manual)

    # pay
    lo, hi = manual.ctc_valid_range_lpa
    pay_obs = [
        (float(r.work_exp), lpa, role_of[r])
        for r in rows
        if _is_working(r)
        and r.work_exp is not None
        and (lpa := r.comp_lpa) is not None
        and lo <= lpa <= hi
    ]
    ctc = fit_ctc(pay_obs, shrinkage_k=manual.ctc_shrinkage_k)

    edu = Counter(
        manual.survey_education[r.education] for r in rows if r.education in manual.survey_education
    )
    org = Counter(
        manual.survey_org_size[r.org_size] for r in rows if r.org_size in manual.survey_org_size
    )

    priors = MarketPriors(
        version="1.0.0",
        source=SourceInfo(
            name="Stack Overflow Developer Survey (India subset)",
            version=str(so.SURVEY_YEAR),
            license=so.LICENSE,
            attribution=so.ATTRIBUTION,
            sha256=source_sha256,
            n_respondents=len(rows),
        ),
        manual_sha256=manual_sha256,
        taxonomy_version=taxonomy.version,
        role_weights={r: round(w, 6) for r, w in role_weights.items()},
        role_counts={r: role_counts.get(r, 0) for r in RoleFamily},
        experience_quantiles=_quantiles(exp, EXPERIENCE_QUANTILES),
        skill_probs=skill_probs,
        skill_base_rate=skill_base_rate,
        ctc=ctc,
        education_weights=_weights(
            Counter({e.value: n for e, n in edu.items()}), [e.value for e in EducationLevel]
        ),
        org_size_weights=_weights(
            Counter({s.value: n for s, n in org.items()}), [s.value for s in CompanySize]
        ),
        manual=manual,
    )
    priors.check_against(taxonomy)
    return priors


def build(
    survey_path: Path | None = None,
    manual_path: Path = MANUAL_PRIORS_PATH,
    out_path: Path = MARKET_PRIORS_PATH,
) -> MarketPriors:
    survey_path = survey_path or so.default_dir() / "survey_results_public.csv"
    if not survey_path.exists():
        raise FileNotFoundError(f"{survey_path} not found: run `make so-survey` first")
    manual = ManualPriors.load(manual_path)
    rows = list(so.read_rows(survey_path))
    priors = fit_priors(
        rows,
        manual,
        load_taxonomy(),
        load_matcher(),
        source_sha256=hashlib.sha256(survey_path.read_bytes()).hexdigest(),
        manual_sha256=hashlib.sha256(manual_path.read_bytes()).hexdigest(),
    )
    priors.save(out_path)
    return priors


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit market priors from the SO survey")
    parser.add_argument("--survey", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=MARKET_PRIORS_PATH)
    args = parser.parse_args()
    p = build(args.survey, out_path=args.out)
    print(
        f"priors written to {args.out}: {p.source.n_respondents} respondents, "
        f"pay curve from {p.ctc.n_obs} answers (slope {p.ctc.slope}, sigma {p.ctc.sigma})"
    )


if __name__ == "__main__":
    main()
