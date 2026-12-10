"""Unit tests for the seed + O*NET merge, using small hand-made O*NET rows."""

from __future__ import annotations

import pytest

from talentmatch.sources.onet import SoftwareSkillRow
from talentmatch.taxonomy import Taxonomy
from talentmatch.taxonomy.build import build, candidate_names

DEV = "Object or component oriented development software"


def row(
    example: str,
    soc: str = "15-1252.00",
    *,
    hot: bool = False,
    element: str = DEV,
    in_demand: bool = False,
) -> SoftwareSkillRow:
    return SoftwareSkillRow(soc, "occ", example, element, hot, in_demand)


@pytest.mark.parametrize(
    ("example", "expected"),
    [
        ("Oracle Java", ["Oracle Java", "Java"]),
        ("Microsoft Azure software", ["Microsoft Azure software", "Microsoft Azure", "Azure"]),
        ("Structured query language SQL", ["Structured query language SQL", "SQL"]),
        (
            "Amazon Web Services AWS CloudFormation",
            ["Amazon Web Services AWS CloudFormation", "CloudFormation"],
        ),
        ("Python", ["Python"]),
    ],
)
def test_candidate_names(example: str, expected: list[str]) -> None:
    assert candidate_names(example) == expected


def test_matches_enrich_seed_skills(seed: Taxonomy) -> None:
    rows = [
        row("Oracle Java", hot=True),
        row("Oracle Java", "15-1253.00", in_demand=True),
        row("Python", "99-9999.00", hot=True),  # non-tech occupation: ignored
    ]
    tax, report = build(seed, rows)
    java = tax.get("java")
    assert java.hot_technology
    assert java.in_demand
    assert java.onet_occupations == ["15-1252.00", "15-1253.00"]
    assert not tax.get("python").hot_technology
    assert report.tech_rows == 2


def test_explicit_onet_names(seed: Taxonomy) -> None:
    tax, _ = build(seed, [row("KornShell", hot=True)])
    assert tax.get("bash").hot_technology


def test_new_skill_added_only_if_hot_and_common(seed: Taxonomy) -> None:
    rows = [
        row("Extensible markup language XML", "15-1252.00", hot=True),
        row("Extensible markup language XML", "15-1254.00"),
        row("Common business oriented language COBOL", "15-1252.00"),  # not hot
        row("Common business oriented language COBOL", "15-1251.00"),
        row("Rare Thing", "15-1252.00", hot=True),  # one occupation only
    ]
    tax, report = build(seed, rows)
    xml = tax.get("onet_xml")
    assert xml.name == "XML"
    assert "Extensible markup language XML" in xml.aliases
    assert xml.source == "onet"
    assert "onet_cobol" not in tax
    assert report.skipped_not_hot == 1
    assert report.skipped_rare == 1


def test_all_onet_mode_keeps_non_hot(seed: Taxonomy) -> None:
    rows = [row("Common business oriented language COBOL", s) for s in ("15-1252.00", "15-1251.00")]
    tax, _ = build(seed, rows, only_hot=False)
    assert "onet_cobol" in tax


def test_non_dev_categories_skipped(seed: Taxonomy) -> None:
    rows = [
        row("Some Mail Client", s, hot=True, element="Electronic mail software")
        for s in ("15-1252.00", "15-1251.00")
    ]
    tax, report = build(seed, rows)
    assert report.skipped_category == 1
    assert len(tax) == len(seed)


def test_product_names_keep_full_name(seed: Taxonomy) -> None:
    rows = [row("Eclipse IDE", s, hot=True) for s in ("15-1252.00", "15-1251.00")]
    tax, _ = build(seed, rows)
    assert tax.get("onet_eclipse_ide").name == "Eclipse IDE"


def test_build_is_deterministic(seed: Taxonomy) -> None:
    rows = [
        row("Oracle Java", hot=True),
        row("JavaScript Object Notation JSON", hot=True),
        row("JavaScript Object Notation JSON", "15-1254.00"),
    ]
    a, _ = build(seed, rows)
    b, _ = build(seed, list(reversed(rows)))
    assert a.model_dump_json() == b.model_dump_json()
