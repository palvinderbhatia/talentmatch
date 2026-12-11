# TalentMatch

A two-sided job ↔ candidate recommendation system for the Indian tech job market. It is built to production standards on a free and open-source stack, at laptop scale.

- Requirements: [docs/requirements.md](docs/requirements.md)
- Data sources: [docs/data-sources.md](docs/data-sources.md)
- Decisions: [docs/adr/](docs/adr/)

## Quick start

```bash
make setup        # uv sync (Python 3.12)
make check        # ruff + mypy --strict + pytest
make taxonomy     # download O*NET 31.0 and rebuild data/taxonomy/skills.json
make priors       # download the Stack Overflow survey and refit data/priors/market_priors.json
make synthetic    # generate data/processed/synthetic/small-seed42 (SCALE=tiny|small|laptop)
make simulate     # simulate 30 days of feed visits and hiring on that dataset (same SCALE)
make resumes      # render resume text + gold skill spans for that dataset (same SCALE)
```

```python
from talentmatch.taxonomy import load_matcher

m = load_matcher()
m.extract_ids("5 yrs Java/Spring Boot, K8s on GCP, strong DSA & OOPS")
# ['java', 'spring_boot', 'kubernetes', 'gcp', 'dsa', 'oop']
m.lookup("Kubernates")  # SkillMatch(skill_id='kubernetes', method='fuzzy', score=90.0)
```

## Layout

| Path | What |
|---|---|
| `src/talentmatch/schemas/` | Domain contracts: candidate, job, company, application, interaction event |
| `src/talentmatch/taxonomy/` | Skill taxonomy model, tokenizer, matcher, seed + O*NET build |
| `src/talentmatch/sources/` | Third-party data downloaders (O*NET, Stack Overflow survey) |
| `src/talentmatch/datagen/` | Market priors, latent ground truth, synthetic generator, true utilities, logging policies, behaviour simulator |
| `data/taxonomy/` | `seed_skills.yaml` (curated, the source of truth) and `skills.json` (built) |
| `data/priors/` | `manual.yaml` (market assumptions) and `market_priors.json` (fitted, committed) |
| `data/raw/` | Downloaded data (git-ignored) |
| `data/processed/synthetic/` | Generated datasets, simulated logs and resume text: `public/`, `pii/`, `documents/`, `oracle/` (git-ignored) |

## Status

| Phase | |
|---|---|
| 0. Requirements | ✅ |
| 1. Data-source strategy | ✅ |
| 2. Schemas, taxonomy, synthetic generator | ✅ including the behaviour simulator (4.1M events at laptop scale) |

Includes information from the O*NET 31.0 Database (USDOL/ETA), CC BY 4.0, and the Stack Overflow
Developer Survey 2026 (Stack Exchange Inc.), ODbL 1.0. See [data/SOURCES.md](data/SOURCES.md).
