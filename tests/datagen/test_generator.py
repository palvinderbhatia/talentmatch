import statistics
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest

from talentmatch.datagen.generator import GenConfig, Generator, World
from talentmatch.datagen.io import TABLES, read_table, write_world
from talentmatch.datagen.latent import CandidateLatent
from talentmatch.datagen.priors import MarketPriors
from talentmatch.datagen.utility import Oracle, related_index, sigmoid
from talentmatch.schemas.entities import Candidate
from talentmatch.schemas.enums import JobStatus, RoleFamily, Seniority
from talentmatch.taxonomy import Taxonomy

CONFIG = GenConfig(seed=7, n_companies=30, n_jobs=300, n_candidates=1500)


@pytest.fixture(scope="module")
def generator(market_priors: MarketPriors, taxonomy: Taxonomy) -> Generator:
    return Generator(market_priors, taxonomy, CONFIG)


@pytest.fixture(scope="module")
def world(generator: Generator) -> World:
    return generator.generate()


@pytest.fixture(scope="module")
def oracle(world: World, taxonomy: Taxonomy) -> Oracle:
    return Oracle(
        seed=CONFIG.seed,
        candidates={c.candidate_id: c for c in world.candidates},
        candidate_latents={c.candidate_id: c for c in world.candidate_latents},
        jobs={j.job_id: j for j in world.jobs},
        job_latents={j.job_id: j for j in world.job_latents},
        companies={c.company_id: c for c in world.companies},
        related=related_index({s.id: list(s.related) for s in taxonomy.skills}),
    )


# ----------------------------------------------------------------------------- structure
def test_counts_and_ids(world: World) -> None:
    assert len(world.companies) == len(world.company_latents) == CONFIG.n_companies
    assert len(world.jobs) == len(world.job_latents) == CONFIG.n_jobs
    assert len(world.candidates) == len(world.candidate_latents) == len(world.candidate_pii)
    assert [c.candidate_id for c in world.candidates] == [
        c.candidate_id for c in world.candidate_latents
    ]
    assert len({c.candidate_id for c in world.candidates}) == CONFIG.n_candidates


def test_jobs_reference_existing_companies_and_recruiters(world: World) -> None:
    recruiters = {r.recruiter_id: r.company_id for r in world.recruiters}
    for j in world.jobs:
        assert recruiters[j.recruiter_id] == j.company_id


def test_job_status_follows_expiry(world: World) -> None:
    for j in world.jobs:
        assert (j.status is JobStatus.OPEN) == (j.expires_at > CONFIG.as_of)
    assert any(j.status is JobStatus.CLOSED for j in world.jobs)


# ----------------------------------------------------------------------------- reproducibility
def test_same_seed_same_world(generator: Generator, world: World) -> None:
    again = generator.generate()
    assert again.candidates == world.candidates
    assert again.jobs == world.jobs
    assert again.candidate_pii == world.candidate_pii


def test_entities_do_not_depend_on_counts(
    market_priors: MarketPriors, taxonomy: Taxonomy, world: World
) -> None:
    """Per-entity random streams: more jobs or candidates must not change existing ones."""
    bigger = replace(CONFIG, n_jobs=CONFIG.n_jobs + 50, n_candidates=CONFIG.n_candidates + 100)
    gen = Generator(market_priors, taxonomy, bigger)
    assert gen.candidate(17) == (world.candidates[16], world.candidate_latents[16])
    other = gen.generate()
    assert other.jobs[: CONFIG.n_jobs] == world.jobs


def test_different_seed_different_world(
    market_priors: MarketPriors, taxonomy: Taxonomy, world: World
) -> None:
    gen = Generator(market_priors, taxonomy, replace(CONFIG, seed=CONFIG.seed + 1))
    assert gen.candidate(1)[0] != world.candidates[0]


# ----------------------------------------------------------------------------- realism
def test_role_mix_follows_priors(world: World, market_priors: MarketPriors) -> None:
    counts = Counter(c.role_family for c in world.candidates)
    n = len(world.candidates)
    for role, w in market_priors.role_weights.items():
        sd = (w * (1 - w) / n) ** 0.5
        assert abs(counts[role] / n - w) < 4 * sd + 0.005, role


def test_seniority_mix_follows_manual(world: World, market_priors: MarketPriors) -> None:
    counts = Counter(c.seniority for c in world.candidates)
    n = len(world.candidates)
    for s, w in market_priors.manual.candidate_seniority.items():
        assert abs(counts[s] / n - w) < 0.05, s


def test_pay_rises_with_experience(world: World) -> None:
    def median_pay(lo: float, hi: float) -> float:
        return statistics.median(
            c.current_ctc_lpa
            for c in world.candidates
            if lo <= c.total_experience_years < hi and c.current_ctc_lpa is not None
        )

    assert median_pay(1, 3) < median_pay(3, 6) < median_pay(6, 10) < median_pay(10, 41)


def test_expected_pay_is_above_current(world: World) -> None:
    raises = [c.expected_ctc_lpa / c.current_ctc_lpa for c in world.candidates if c.current_ctc_lpa]
    assert 1.2 < statistics.median(raises) < 1.6


def test_observed_skills_are_a_noisy_view_of_true_skills(world: World) -> None:
    recall, precision = [], []
    for c, cl in zip(world.candidates, world.candidate_latents, strict=True):
        true = {s.skill_id for s in cl.skills}
        recall.append(len(true & c.skill_ids) / len(true))
        precision.append(len(true & c.skill_ids) / len(c.skill_ids))
    assert 0.65 < statistics.mean(recall) < 0.9  # people omit skills
    assert 0.85 < statistics.mean(precision) < 0.99  # and pad a few


def test_job_skills_fit_the_role(world: World, market_priors: MarketPriors) -> None:
    """Most required skills should be typical for the role (top of P(skill | role))."""
    hits = total = 0
    for j in world.jobs:
        probs = market_priors.skill_probs[j.role_family]
        typical = set(sorted(probs, key=lambda s: -probs[s])[:25])
        hits += len(j.required_skill_ids & typical)
        total += len(j.required_skill_ids)
    assert hits / total > 0.75


def test_freshers_have_no_long_notice(world: World) -> None:
    for c, cl in zip(world.candidates, world.candidate_latents, strict=True):
        if cl.current_company_type is None:
            assert c.notice_period == 0
            assert c.current_ctc_lpa is None


def test_pii_is_fake_and_separate(world: World) -> None:
    assert all(p.email.endswith("@example.com") for p in world.candidate_pii)
    assert all(p.phone is None for p in world.candidate_pii)
    assert "full_name" not in Candidate.model_fields
    assert "email" not in CandidateLatent.model_fields


# ----------------------------------------------------------------------------- ground truth
def test_same_role_pairs_fit_better(world: World, oracle: Oracle) -> None:
    same: list[float] = []
    cross: list[float] = []
    for c in world.candidates[:200]:
        for j in world.jobs[:60]:
            p = sigmoid(oracle.recruiter_utility(j.job_id, c.candidate_id))
            (same if c.role_family is j.role_family else cross).append(p)
    assert statistics.mean(same) > statistics.mean(cross) + 0.05


def test_each_candidate_has_a_few_good_jobs(world: World, oracle: Oracle) -> None:
    """Ranking only matters if good matches stand out from a long tail of poor ones."""
    open_jobs = [j.job_id for j in world.jobs if j.status is JobStatus.OPEN]
    best, median = [], []
    for c in world.candidates[:100]:
        scores = sorted(oracle.match_probability(c.candidate_id, j) for j in open_jobs)
        best.append(scores[-1])
        median.append(scores[len(scores) // 2])
    assert statistics.median(best) > 0.25
    assert statistics.mean(median) < 0.08


def test_under_experienced_candidates_score_lower(world: World, oracle: Oracle) -> None:
    lead_jobs = [j for j in world.jobs if j.seniority is Seniority.LEAD][:20]
    by_years = sorted(world.candidate_latents, key=lambda c: c.true_experience_years)
    juniors, seniors = by_years[:150], by_years[-150:]

    def mean_u(cands: list[CandidateLatent]) -> float:
        return statistics.mean(
            oracle.recruiter_utility(j.job_id, c.candidate_id, noise=False)
            for j in lead_jobs
            for c in cands
        )

    assert mean_u(juniors) < mean_u(seniors)


def test_oracle_noise_toggle(world: World, oracle: Oracle) -> None:
    c, j = world.candidates[0].candidate_id, world.jobs[0].job_id
    assert oracle.candidate_utility(c, j) == oracle.candidate_utility(c, j)
    assert oracle.candidate_utility(c, j) != oracle.candidate_utility(c, j, noise=False)


# ----------------------------------------------------------------------------- io
def test_write_and_read_round_trip(world: World, tmp_path: Path) -> None:
    manifest = write_world(world, tmp_path, inputs={})
    files = manifest["files"]
    assert isinstance(files, dict)
    for folder, name, model, attr in TABLES:
        rel = f"{folder}/{name}.parquet"
        assert files[rel]["rows"] == len(getattr(world, attr))
        assert read_table(tmp_path / rel, model) == getattr(world, attr), rel


def test_output_bytes_are_deterministic(world: World, tmp_path: Path) -> None:
    a = write_world(world, tmp_path / "a", inputs={})
    b = write_world(world, tmp_path / "b", inputs={})
    assert a["files"] == b["files"]


def test_config_validation() -> None:
    with pytest.raises(ValueError, match="unknown scale"):
        GenConfig.for_scale("huge")
    with pytest.raises(ValueError, match=">= 1"):
        GenConfig(n_jobs=0)
    assert GenConfig.for_scale("laptop").n_candidates == 100_000


def test_role_titles_cover_all_roles() -> None:
    from talentmatch.datagen.generator import ROLE_TITLES

    assert set(ROLE_TITLES) == set(RoleFamily)
