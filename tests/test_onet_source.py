from pathlib import Path

import pytest

from talentmatch.sources import onet

DEV = "Object or component oriented development software"
SAMPLE = "\n".join(
    [
        "O*NET-SOC Code,Title,Workplace Example,Element ID,Element Name,Hot Technology,In Demand",
        f"15-1252.00,Software Developers,Python,2.E.6.c,{DEV},Y,Y",
        f"15-1252.00,Software Developers, Oracle Java ,2.E.6.c,{DEV},N,N",
    ]
)


def test_read_software_skills(tmp_path: Path) -> None:
    path = tmp_path / "software_skills.csv"
    path.write_text(SAMPLE, encoding="utf-8")
    rows = list(onet.read_software_skills(path))
    assert [r.example for r in rows] == ["Python", "Oracle Java"]
    assert rows[0].hot_technology
    assert rows[0].in_demand
    assert not rows[1].hot_technology
    assert rows[0].soc_code == "15-1252.00"


def test_urls_follow_versioned_layout() -> None:
    assert onet.base_url("31.0").endswith("/db_31_0_csv")
    assert onet.default_dir("31.0").parts[-2:] == ("onet", "31.0")


@pytest.mark.network
def test_download(tmp_path: Path) -> None:
    out = onet.download(dest_dir=tmp_path)
    assert (out / "MANIFEST.json").exists()
    assert (out / "software_skills.csv").stat().st_size > 1_000_000
