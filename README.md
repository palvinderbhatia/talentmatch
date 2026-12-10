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
| `src/talentmatch/sources/` | Third-party data downloaders (O*NET) |
| `data/taxonomy/` | `seed_skills.yaml` (curated, the source of truth) and `skills.json` (built) |
| `data/raw/` | Downloaded data (git-ignored) |

## Status

| Phase | |
|---|---|
| 0. Requirements | ✅ |
| 1. Data-source strategy | ✅ |
| 2. Schemas, taxonomy, synthetic generator | 🚧 schemas + taxonomy done, generator next |

Includes information from the O*NET 31.0 Database (USDOL/ETA), CC BY 4.0. See [data/SOURCES.md](data/SOURCES.md).
