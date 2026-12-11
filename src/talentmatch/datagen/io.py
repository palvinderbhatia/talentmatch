"""Write and read a generated dataset.

Layout of ``data/processed/synthetic/<scale>-seed<seed>/``::

    public/     companies, recruiters, jobs, candidates   <- what models may read
    pii/        candidate_pii                             <- names and emails, never features
    oracle/     *_latent                                  <- ground truth: simulator + eval only
    manifest.json                                         <- config, inputs, counts, checksums

Parquet files are written with a fixed writer configuration, so the same inputs give the
same bytes: the manifest's checksums double as a regression test for determinism.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections.abc import Sequence
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import BaseModel

from talentmatch.datagen.generator import SCALES, GenConfig, Generator, World
from talentmatch.datagen.latent import CandidateLatent, CompanyLatent, JobLatent
from talentmatch.datagen.priors import MARKET_PRIORS_PATH, MarketPriors
from talentmatch.paths import PROCESSED_DIR, SKILLS_PATH
from talentmatch.schemas.entities import (
    Candidate,
    CandidatePII,
    Company,
    Job,
    Recruiter,
)
from talentmatch.taxonomy import load_taxonomy

SYNTHETIC_DIR = PROCESSED_DIR / "synthetic"

# (folder, table name, model, World attribute)
TABLES: tuple[tuple[str, str, type[BaseModel], str], ...] = (
    ("public", "companies", Company, "companies"),
    ("public", "recruiters", Recruiter, "recruiters"),
    ("public", "jobs", Job, "jobs"),
    ("public", "candidates", Candidate, "candidates"),
    ("pii", "candidate_pii", CandidatePII, "candidate_pii"),
    ("oracle", "company_latent", CompanyLatent, "company_latents"),
    ("oracle", "job_latent", JobLatent, "job_latents"),
    ("oracle", "candidate_latent", CandidateLatent, "candidate_latents"),
)


def default_dir(scale: str, seed: int) -> Path:
    return SYNTHETIC_DIR / f"{scale}-seed{seed}"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_table(records: Sequence[BaseModel], path: Path) -> None:
    rows = [r.model_dump(mode="python") for r in records]
    table = pa.Table.from_pylist(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".parquet.part")
    pq.write_table(table, tmp, compression="zstd", write_statistics=True)
    tmp.replace(path)


def read_table[M: BaseModel](path: Path, model: type[M]) -> list[M]:
    """Read a table back into validated domain objects (the round trip is the contract)."""
    rows = pq.read_table(path).to_pylist()
    return [model.model_validate(row) for row in rows]


def load_world(out_dir: Path) -> World:
    """Read a generated dataset back, including its config, as validated objects."""
    manifest = json.loads((out_dir / "manifest.json").read_text())
    cfg = manifest["config"]
    world = World(
        config=GenConfig(
            seed=cfg["seed"],
            n_companies=cfg["n_companies"],
            n_jobs=cfg["n_jobs"],
            n_candidates=cfg["n_candidates"],
            as_of=datetime.fromisoformat(cfg["as_of"]),
        )
    )
    for folder, name, model, attr in TABLES:
        setattr(world, attr, read_table(out_dir / folder / f"{name}.parquet", model))
    return world


def write_world(world: World, out_dir: Path, *, inputs: dict[str, object]) -> dict[str, object]:
    files: dict[str, dict[str, object]] = {}
    for folder, name, _, attr in TABLES:
        records = getattr(world, attr)
        path = out_dir / folder / f"{name}.parquet"
        write_table(records, path)
        files[f"{folder}/{name}.parquet"] = {"rows": len(records), "sha256": _sha256(path)}
    cfg = world.config
    manifest: dict[str, object] = {
        "generator": "talentmatch.datagen",
        "package_version": version("talentmatch"),
        "config": {
            "seed": cfg.seed,
            "n_companies": cfg.n_companies,
            "n_jobs": cfg.n_jobs,
            "n_candidates": cfg.n_candidates,
            "as_of": cfg.as_of.isoformat(),
        },
        "inputs": inputs,
        "files": files,
        "access": {
            "public": "features, models, serving",
            "pii": "never a model feature (NFR-S3)",
            "oracle": "behaviour simulator and offline evaluation only",
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the synthetic dataset")
    parser.add_argument("--scale", choices=sorted(SCALES), default="small")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    priors = MarketPriors.load()
    taxonomy = load_taxonomy()
    config = GenConfig.for_scale(args.scale, args.seed)
    out_dir = args.out or default_dir(args.scale, args.seed)
    start = time.perf_counter()
    world = Generator(priors, taxonomy, config).generate()
    inputs: dict[str, object] = {
        "priors_sha256": _sha256(MARKET_PRIORS_PATH),
        "taxonomy_sha256": _sha256(SKILLS_PATH),
        "taxonomy_version": taxonomy.version,
    }
    write_world(world, out_dir, inputs=inputs)
    print(
        f"{len(world.companies)} companies, {len(world.recruiters)} recruiters, "
        f"{len(world.jobs)} jobs, {len(world.candidates)} candidates -> {out_dir} "
        f"({time.perf_counter() - start:.1f}s)"
    )


if __name__ == "__main__":
    main()
