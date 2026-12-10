.PHONY: setup lint format typecheck test test-all check taxonomy onet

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
