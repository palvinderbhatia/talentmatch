"""Filesystem locations used across the project.

Set ``TALENTMATCH_HOME`` to override the project root (e.g. inside containers).
"""

from __future__ import annotations

import os
from pathlib import Path


def project_root() -> Path:
    env = os.environ.get("TALENTMATCH_HOME")
    if env:
        return Path(env).resolve()
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").exists():
            return parent
    return Path.cwd()


ROOT = project_root()
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"  # downloaded third-party data: git-ignored
INTERIM_DIR = DATA_DIR / "interim"  # git-ignored
PROCESSED_DIR = DATA_DIR / "processed"  # git-ignored
TAXONOMY_DIR = DATA_DIR / "taxonomy"  # curated + built taxonomy: committed

SEED_SKILLS_PATH = TAXONOMY_DIR / "seed_skills.yaml"
SKILLS_PATH = TAXONOMY_DIR / "skills.json"
