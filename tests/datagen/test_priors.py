import math

import pytest

from talentmatch.datagen.priors import (
    MANUAL_PRIORS_PATH,
    ManualPriors,
    MarketPriors,
    fit_ctc,
    fit_priors,
    fit_skill_probs,
    map_techs,
)
from talentmatch.schemas.enums import RoleFamily
from talentmatch.sources.stackoverflow import SurveyRow
from talentmatch.taxonomy import SkillMatcher, Taxonomy


@pytest.fixture(scope="module")
def manual() -> ManualPriors:
    return ManualPriors.load(MANUAL_PRIORS_PATH)


def _row(i: int, role: str, exp: int, lpa: float | None, techs: tuple[str, ...]) -> SurveyRow:
    return SurveyRow(
        response_id=str(i),
        role=role,
        employment="Employed",
        work_exp=exp,
        education="Bachelor's degree (B.A., B.S., B.Eng., etc.)",
        org_size="20 to 99 employees",
        work_setting="Remote",
        comp_inr=None if lpa is None else lpa * 100_000,
        techs=techs,
    )


# ----------------------------------------------------------------------------- committed file
def test_committed_priors_load_and_match_taxonomy(
    market_priors: MarketPriors, taxonomy: Taxonomy
) -> None:
    market_priors.check_against(taxonomy)
    assert market_priors.taxonomy_version == taxonomy.version
    assert set(market_priors.role_weights) == set(RoleFamily)


def test_committed_priors_are_up_to_date_with_manual(market_priors: MarketPriors) -> None:
    """Editing manual.yaml without `make priors` would silently generate stale data."""
    import hashlib

    digest = hashlib.sha256(MANUAL_PRIORS_PATH.read_bytes()).hexdigest()
    assert market_priors.manual_sha256 == digest, "manual.yaml changed: run `make priors`"


def test_pay_curve_rises_with_experience(market_priors: MarketPriors) -> None:
    ctc = market_priors.ctc
    pays = [ctc.median_lpa(y, RoleFamily.BACKEND) for y in (0, 2, 5, 10, 20)]
    assert pays == sorted(pays)
    assert 2 < pays[0] < 8  # fresher pay in LPA, sane for India


# ----------------------------------------------------------------------------- fitting
def test_map_techs_uses_overrides_and_exact_matches(
    matcher: SkillMatcher, manual: ManualPriors
) -> None:
    got = map_techs(
        ["HTML/CSS", "Java", "VBA", "Preact", "SomethingUnknown"],
        matcher,
        manual.survey_tech_overrides,
    )
    assert got == {"html", "css", "java", "react"}  # VBA dropped on purpose


def test_skill_shrinkage_borrows_from_group_not_everyone(manual: ManualPriors) -> None:
    # 60 full-stack devs use React; 40 DevOps engineers (same infra group as security) use
    # Linux; only 2 security people answered.
    rows = (
        [(RoleFamily.FULLSTACK, {"react"})] * 60
        + [(RoleFamily.DEVOPS_SRE, {"linux"})] * 40
        + [(RoleFamily.SECURITY, {"linux"})] * 2
    )
    probs, base = fit_skill_probs(rows, manual)
    sec = probs[RoleFamily.SECURITY]
    assert base["react"] > 0.5  # React dominates India-wide...
    assert sec.get("react", 0.0) < 0.5 * base["react"]  # ...but security borrows from infra
    assert sec["linux"] > 0.7


def test_skill_shrinkage_falls_back_to_everyone_for_empty_groups(manual: ManualPriors) -> None:
    rows = [(RoleFamily.FULLSTACK, {"react"})] * 50
    probs, _ = fit_skill_probs(rows, manual)
    assert probs[RoleFamily.SECURITY]["react"] > 0.5  # nothing closer to borrow from


def test_anchor_skills_set_a_floor(manual: ManualPriors) -> None:
    probs, _ = fit_skill_probs([(RoleFamily.QA_SDET, {"java"})], manual)
    anchor = manual.anchor_skills[RoleFamily.QA_SDET]["selenium"]
    assert probs[RoleFamily.QA_SDET]["selenium"] == anchor


def test_fit_ctc_recovers_slope_and_trims_outliers() -> None:
    obs = [
        (float(y), round(3.0 * math.exp(0.8 * math.log1p(y)), 3), RoleFamily.BACKEND)
        for y in range(0, 25)
        for _ in range(3)
    ]
    obs.append((5.0, 149.0, RoleFamily.BACKEND))  # a typo-like outlier
    m = fit_ctc(obs, shrinkage_k=15)
    assert m.slope == pytest.approx(0.8, abs=0.02)
    assert m.n_obs == len(obs) - 1  # the outlier was trimmed


def test_fit_ctc_shrinks_small_role_offsets() -> None:
    base = [(float(y), 5.0 * (1 + y), RoleFamily.BACKEND) for y in range(20) for _ in range(5)]
    few = [(3.0, 5.0 * 4 * 2.0, RoleFamily.SECURITY)] * 2  # 2 people paid 2x
    m = fit_ctc(base + few, shrinkage_k=15, trim_sigma=100)
    raw = math.log(2.0)
    assert 0 < m.role_offset[RoleFamily.SECURITY] < raw / 2  # pulled hard toward 0


def test_fit_ctc_needs_data() -> None:
    with pytest.raises(ValueError, match="at least 10"):
        fit_ctc([(1.0, 5.0, None)], shrinkage_k=1)


def test_fit_priors_end_to_end(
    manual: ManualPriors, taxonomy: Taxonomy, matcher: SkillMatcher
) -> None:
    rows = [
        _row(
            i,
            "Developer, back-end" if i % 2 else "Data engineer",
            1 + i % 15,
            6.0 + i % 15 * 2,
            ("Java", "PostgreSQL") if i % 2 else ("Python", "SQL"),
        )
        for i in range(60)
    ]
    p = fit_priors(rows, manual, taxonomy, matcher)
    assert p.role_counts[RoleFamily.BACKEND] == 30
    java = {r: p.skill_probs[r].get("java", 0.0) for r in RoleFamily}
    assert java[RoleFamily.BACKEND] > java[RoleFamily.DATA_ENGINEER]
    assert p.ctc.slope > 0
    assert math.isclose(sum(p.role_weights.values()), 1.0, abs_tol=1e-4)


def test_manual_priors_reject_bad_distributions(manual: ManualPriors) -> None:
    data = manual.model_dump()
    data["city_weights"] = {"bengaluru": 0.9}
    with pytest.raises(ValueError, match="city_weights"):
        ManualPriors.model_validate(data)
