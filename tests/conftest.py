from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from talentmatch.datagen.priors import MarketPriors
from talentmatch.paths import SEED_SKILLS_PATH, SKILLS_PATH
from talentmatch.taxonomy import SkillMatcher, Taxonomy

T0 = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)


@pytest.fixture(scope="session")
def seed() -> Taxonomy:
    return Taxonomy.load_seed(SEED_SKILLS_PATH)


@pytest.fixture(scope="session")
def taxonomy() -> Taxonomy:
    return Taxonomy.load(SKILLS_PATH)


@pytest.fixture(scope="session")
def matcher(taxonomy: Taxonomy) -> SkillMatcher:
    return SkillMatcher(taxonomy)


@pytest.fixture(scope="session")
def market_priors() -> MarketPriors:
    return MarketPriors.load()


@pytest.fixture
def candidate_data() -> dict[str, Any]:
    return {
        "candidate_id": "cand_000001",
        "headline": "Backend Engineer",
        "role_family": "backend",
        "total_experience_years": 4.5,
        "skills": [
            {"skill_id": "java", "years": 4.5, "proficiency": "advanced"},
            {"skill_id": "spring_boot", "years": 3},
            {"skill_id": "kafka"},
        ],
        "current_city": "bengaluru",
        "preferred_cities": ["bengaluru", "hyderabad"],
        "open_to_remote": True,
        "current_ctc_lpa": 18.0,
        "expected_ctc_lpa": 26.0,
        "notice_period": 60,
        "created_at": T0,
        "last_active_at": T0 + timedelta(days=3),
    }


@pytest.fixture
def job_data() -> dict[str, Any]:
    return {
        "job_id": "job_000001",
        "company_id": "comp_000001",
        "recruiter_id": "rec_000001",
        "title": "Senior Backend Engineer",
        "role_family": "backend",
        "seniority": "senior",
        "required_skills": [{"skill_id": "java"}, {"skill_id": "spring_boot", "min_years": 3}],
        "nice_to_have_skills": [{"skill_id": "kafka"}],
        "min_experience_years": 4,
        "max_experience_years": 8,
        "min_ctc_lpa": 20,
        "max_ctc_lpa": 35,
        "locations": ["bengaluru"],
        "work_mode": "hybrid",
        "posted_at": T0,
        "expires_at": T0 + timedelta(days=30),
    }
