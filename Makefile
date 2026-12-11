.PHONY: setup lint format typecheck test test-all check taxonomy onet so-survey priors synthetic simulate resumes

setup:            ## install all dependencies into .venv
	uv sync

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff check --fix .
	uv run ruff format .

typecheck:
	uv run mypy src tests

test:             ## offline tests
	uv run pytest -m "not network" --cov=talentmatch --cov-report=term-missing

test-all:         ## includes tests that hit the internet
	uv run pytest --cov=talentmatch

check: lint typecheck test   ## what CI runs

onet:             ## download O*NET 31.0 into data/raw (git-ignored)
	uv run tm-download-onet

taxonomy: onet    ## rebuild data/taxonomy/skills.json from seed + O*NET
	uv run tm-build-taxonomy

so-survey:        ## download the Stack Overflow survey (about 120 MB) into data/raw
	uv run tm-download-so-survey

priors: so-survey ## refit data/priors/market_priors.json from the survey + manual.yaml
	uv run tm-fit-priors

SCALE ?= small
SEED ?= 42
synthetic:        ## generate data/processed/synthetic/<scale>-seed<seed> (SCALE=tiny|small|laptop)
	uv run tm-generate --scale $(SCALE) --seed $(SEED)

simulate:         ## simulate 30 days of feed visits and hiring on the generated dataset
	uv run tm-simulate --scale $(SCALE) --seed $(SEED)

resumes:          ## render resume text + gold labels for the generated candidates (same SCALE)
	uv run tm-resumes --scale $(SCALE) --seed $(SEED)
