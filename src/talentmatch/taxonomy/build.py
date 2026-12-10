"""Build ``skills.json``: the curated seed enriched with O*NET 31.0 Software Skills.

Steps
1. Load and validate the curated seed (the source of truth for ids and aliases).
2. Keep O*NET rows for tech occupations only (SOC 15-12xx, data scientists, IT managers).
3. Map each O*NET example onto a seed skill: explicit ``onet_names``, then a cleaned name
   (vendor prefix and " software" suffix removed, trailing acronym tried). No fuzzy matching
   here, because a wrong mapping in the taxonomy would silently corrupt every feature built on it.
4. Matched: attach the Hot Technology / In Demand flags and the occupation codes.
5. Unmatched: add as ``source="onet"`` skills only when O*NET flags them as Hot Technology,
   they are development-relevant, and they appear in at least ``min_occupations`` tech
   occupations. This keeps legacy and niche products out.
6. Write deterministic output: sorted, no timestamps, seed checksum included.
"""

from __future__ import annotations

import argparse
import hashlib
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from talentmatch.paths import SEED_SKILLS_PATH, SKILLS_PATH
from talentmatch.schemas.enums import SkillCategory
from talentmatch.sources.onet import (
    ONET_VERSION,
    SoftwareSkillRow,
    default_dir,
    read_software_skills,
)
from talentmatch.taxonomy.matcher import SkillMatcher
from talentmatch.taxonomy.models import Skill, Taxonomy
from talentmatch.taxonomy.normalize import key, slugify

TECH_SOC_PREFIXES = ("15-12", "15-2051", "11-3021")
EXCLUDED_SOC = frozenset(
    {
        "15-1211.01",  # Health Informatics Specialists
        "15-1299.02",  # GIS Technologists
        "15-1299.03",  # Document Management Specialists
        "15-2051.02",  # Clinical Data Managers
    }
)

# O*NET commodity categories worth adding as new skills, mapped to our category.
EXTENDABLE_ELEMENTS: dict[str, SkillCategory] = {
    "Development environment software": SkillCategory.TOOL,
    "Web platform development software": SkillCategory.FRONTEND,
    "Object or component oriented development software": SkillCategory.LANGUAGE,
    "Data base management system software": SkillCategory.DATABASE,
    "Data base user interface and query software": SkillCategory.DATABASE,
    "Operating system software": SkillCategory.OS,
    "Program testing software": SkillCategory.TESTING,
    "Application server software": SkillCategory.BACKEND,
    "Analytical or scientific software": SkillCategory.ANALYTICS,
    "Enterprise application integration software": SkillCategory.BACKEND,
    "Business intelligence and data analysis software": SkillCategory.ANALYTICS,
    "Configuration management software": SkillCategory.DEVOPS,
    "Network monitoring software": SkillCategory.DEVOPS,
    "Transaction security and virus protection software": SkillCategory.SECURITY,
    "Cloud-based management software": SkillCategory.CLOUD,
    "Metadata management software": SkillCategory.DATA_ENGINEERING,
}

# Longest first, so "Amazon Web Services AWS " wins over "Amazon ".
VENDOR_PREFIXES = tuple(
    sorted(
        (
            "Amazon Web Services AWS ",
            "Amazon Web Services ",
            "Apple ",
            "Hewlett Packard ",
            "Cisco Systems ",
            "Embarcadero ",
            "Microsoft ",
            "Oracle ",
            "Apache ",
            "Amazon ",
            "Google ",
            "IBM ",
            "Adobe ",
            "Atlassian ",
            "HashiCorp ",
            "Red Hat ",
            "SAP ",
            "The ",
        ),
        key=len,
        reverse=True,
    )
)


def candidate_names(example: str) -> list[str]:
    """Progressively cleaned spellings of an O*NET example name, most specific first."""
    names = [example]
    no_suffix = example.removesuffix(" software").strip()
    names.append(no_suffix)
    for prefix in VENDOR_PREFIXES:
        if no_suffix.startswith(prefix):
            names.append(no_suffix.removeprefix(prefix).strip())
            break
    # "Structured query language SQL" -> "SQL"; "Amazon Simple Storage Service S3" -> "S3"
    last = no_suffix.split()[-1] if no_suffix.split() else ""
    if len(no_suffix.split()) > 1 and len(last) >= 2 and last.isupper():
        names.append(last)
    return list(dict.fromkeys(n for n in names if n))


@dataclass
class BuildReport:
    tech_rows: int = 0
    distinct_examples: int = 0
    matched_examples: int = 0
    seed_skills_enriched: int = 0
    onet_skills_added: int = 0
    unmatched_seed: list[str] = field(default_factory=list)
    skipped_rare: int = 0
    skipped_not_hot: int = 0
    skipped_category: int = 0

    def __str__(self) -> str:
        return (
            f"O*NET tech rows: {self.tech_rows} ({self.distinct_examples} distinct examples)\n"
            f"  matched to seed: {self.matched_examples} examples -> "
            f"{self.seed_skills_enriched} seed skills enriched\n"
            f"  added as new skills: {self.onet_skills_added}\n"
            f"  skipped: {self.skipped_rare} rare (< min occupations), "
            f"{self.skipped_not_hot} not hot, {self.skipped_category} non-dev category\n"
            f"  seed skills with no O*NET evidence: {len(self.unmatched_seed)}"
        )


@dataclass
class _Agg:
    hot: bool = False
    in_demand: bool = False
    occupations: set[str] = field(default_factory=set)
    elements: dict[str, int] = field(default_factory=lambda: defaultdict(int))

    def add(self, row: SoftwareSkillRow) -> None:
        self.hot |= row.hot_technology
        self.in_demand |= row.in_demand
        self.occupations.add(row.soc_code)
        self.elements[row.element] += 1


def is_tech_row(row: SoftwareSkillRow) -> bool:
    return row.soc_code.startswith(TECH_SOC_PREFIXES) and row.soc_code not in EXCLUDED_SOC


def build(
    seed: Taxonomy,
    rows: Iterable[SoftwareSkillRow],
    *,
    onet_version: str | None = ONET_VERSION,
    seed_sha256: str | None = None,
    min_occupations: int = 2,
    only_hot: bool = True,
) -> tuple[Taxonomy, BuildReport]:
    report = BuildReport()
    matcher = SkillMatcher(seed)
    explicit = {key(n): s.id for s in seed.skills for n in s.onet_names}

    per_example: dict[str, _Agg] = defaultdict(_Agg)
    for row in rows:
        if is_tech_row(row):
            report.tech_rows += 1
            per_example[row.example].add(row)
    report.distinct_examples = len(per_example)

    seed_agg: dict[str, _Agg] = defaultdict(_Agg)
    new_skills: dict[str, Skill] = {}
    taken_keys: set[tuple[str, ...]] = set()

    for example in sorted(per_example):
        agg = per_example[example]
        skill_id = explicit.get(key(example))
        if skill_id is None:
            for name in candidate_names(example):
                match = matcher.lookup(name, fuzzy=False)
                if match is not None:
                    skill_id = match.skill_id
                    break
        if skill_id is not None:
            report.matched_examples += 1
            target = seed_agg[skill_id]
            target.hot |= agg.hot
            target.in_demand |= agg.in_demand
            target.occupations |= agg.occupations
            continue

        if len(agg.occupations) < min_occupations:
            report.skipped_rare += 1
            continue
        if only_hot and not agg.hot:
            # Non-hot O*NET entries are mostly legacy tech (COBOL, Delphi, ALGOL) or generic
            # concepts ("Database", "Deployment"): noise for a modern tech market.
            report.skipped_not_hot += 1
            continue
        element = max(agg.elements, key=lambda e: agg.elements[e])
        category = EXTENDABLE_ELEMENTS.get(element)
        if category is None:
            report.skipped_category += 1
            continue
        long_name = example.removesuffix(" software").strip()
        words = long_name.split()
        # "Extensible markup language XML" -> display "XML"; long form kept as an alias.
        # Only when the preceding words spell out a long form (descriptive lowercase words or
        # 3+ words), not a product name: "Eclipse IDE" and "IBM WebSphere MQ" stay as they are.
        head = words[:-1]
        acronym = (
            len(words[-1]) >= 2
            and words[-1].isupper()
            and (any(w.islower() for w in head) or len(head) >= 3)
        )
        clean = words[-1] if acronym else long_name
        new_id = f"onet_{slugify(clean)[:48].rstrip('_')}"
        aliases = list(dict.fromkeys([clean, long_name, example]))
        if new_id in new_skills or any(key(a) in taken_keys for a in aliases):
            continue
        taken_keys.update(key(a) for a in aliases)
        new_skills[new_id] = Skill(
            id=new_id,
            name=clean,
            category=category,
            aliases=[a for a in aliases if a != clean],
            source="onet",
            hot_technology=agg.hot,
            in_demand=agg.in_demand,
            onet_occupations=sorted(agg.occupations),
        )

    enriched: list[Skill] = []
    for skill in seed.skills:
        agg_for_skill = seed_agg.get(skill.id)
        if agg_for_skill is None:
            report.unmatched_seed.append(skill.id)
            enriched.append(skill)
            continue
        enriched.append(
            skill.model_copy(
                update={
                    "hot_technology": agg_for_skill.hot,
                    "in_demand": agg_for_skill.in_demand,
                    "onet_occupations": sorted(agg_for_skill.occupations),
                }
            )
        )
    report.seed_skills_enriched = len(seed_agg)
    report.onet_skills_added = len(new_skills)

    skills = sorted(enriched, key=lambda s: s.id) + sorted(new_skills.values(), key=lambda s: s.id)
    taxonomy = Taxonomy(
        version=seed.version,
        onet_version=onet_version,
        seed_sha256=seed_sha256,
        skills=skills,
    )
    SkillMatcher(taxonomy)  # fail the build on any alias collision introduced by O*NET
    return taxonomy, report


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the skill taxonomy (seed + O*NET)")
    parser.add_argument("--seed", type=Path, default=SEED_SKILLS_PATH)
    parser.add_argument("--onet-dir", type=Path, default=default_dir())
    parser.add_argument("--out", type=Path, default=SKILLS_PATH)
    parser.add_argument("--min-occupations", type=int, default=2)
    parser.add_argument("--no-onet", action="store_true", help="build from the seed only")
    parser.add_argument(
        "--all-onet", action="store_true", help="also add non-hot O*NET technologies"
    )
    args = parser.parse_args()

    seed = Taxonomy.load_seed(args.seed)
    seed_sha = hashlib.sha256(args.seed.read_bytes()).hexdigest()
    if args.no_onet:
        rows: list[SoftwareSkillRow] = []
        onet_version = None
    else:
        path = args.onet_dir / "software_skills.csv"
        if not path.exists():
            raise SystemExit(f"{path} not found: run `uv run tm-download-onet` or pass --no-onet")
        rows = list(read_software_skills(path))
        onet_version = args.onet_dir.name
    taxonomy, report = build(
        seed,
        rows,
        onet_version=onet_version,
        seed_sha256=seed_sha,
        min_occupations=args.min_occupations,
        only_hot=not args.all_onet,
    )
    taxonomy.save(args.out)
    print(report)
    print(f"wrote {len(taxonomy)} skills -> {args.out}")


if __name__ == "__main__":
    main()
