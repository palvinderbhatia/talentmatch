import statistics

import pytest

from talentmatch.datagen.latent import JobLatent, SkillWeight
from talentmatch.datagen.utility import (
    experience_fit,
    pair_noise,
    related_index,
    sigmoid,
    skill_fit,
)


def _job(*skills: tuple[str, float, bool]) -> JobLatent:
    return JobLatent(
        job_id="job_000001",
        skills=[SkillWeight(skill_id=s, weight=w, required=r) for s, w, r in skills],
        true_min_experience_years=2,
        true_max_experience_years=6,
        budget_max_lpa=20,
        attractiveness=0,
        selectivity=0,
    )


JOB = _job(("java", 1.0, True), ("spring_boot", 0.8, True), ("kafka", 0.3, False))
RELATED = related_index({"java": ["kotlin"], "spring_boot": []})


def test_pair_noise_is_deterministic_and_standard_normal() -> None:
    assert pair_noise(1, "a", "b", "x") == pair_noise(1, "a", "b", "x")
    assert pair_noise(1, "a", "b", "x") != pair_noise(1, "b", "a", "x")
    assert pair_noise(1, "a", "b", "x") != pair_noise(2, "a", "b", "x")
    draws = [pair_noise(7, f"c{i}", "j", "s") for i in range(20_000)]
    assert statistics.mean(draws) == pytest.approx(0, abs=0.03)
    assert statistics.stdev(draws) == pytest.approx(1, abs=0.03)


def test_skill_fit_bounds_and_weighting() -> None:
    assert skill_fit({}, JOB, RELATED) == 0
    assert skill_fit({"java": 1, "spring_boot": 1, "kafka": 1}, JOB, RELATED) == pytest.approx(1)
    # Missing a required skill costs more than missing a nice-to-have one.
    no_kafka = skill_fit({"java": 1, "spring_boot": 1}, JOB, RELATED)
    no_spring = skill_fit({"java": 1, "kafka": 1}, JOB, RELATED)
    assert no_kafka > no_spring


def test_skill_fit_filters_required() -> None:
    levels = {"java": 1.0, "spring_boot": 0.5}
    assert skill_fit(levels, JOB, RELATED, required=True) == pytest.approx((1 + 0.4) / 1.8)
    assert skill_fit(levels, JOB, RELATED, required=False) == 0


def test_related_skill_earns_partial_credit() -> None:
    assert skill_fit({"kotlin": 1.0}, JOB, RELATED, required=True) == pytest.approx(0.5 / 1.8)


def test_related_index_is_symmetric() -> None:
    assert RELATED["kotlin"] == frozenset({"java"})


@pytest.mark.parametrize(("years", "expected_sign"), [(4, 0), (1, -1), (12, -1)])
def test_experience_fit(years: float, expected_sign: int) -> None:
    fit = experience_fit(years, 2, 6)
    assert (fit > 0) - (fit < 0) == expected_sign


def test_under_qualified_hurts_more_than_over_qualified() -> None:
    assert experience_fit(1, 2, 6) < experience_fit(7, 2, 6)


def test_sigmoid_is_stable_at_extremes() -> None:
    assert sigmoid(-1000) == pytest.approx(0)
    assert sigmoid(1000) == pytest.approx(1)
    assert sigmoid(0) == 0.5
