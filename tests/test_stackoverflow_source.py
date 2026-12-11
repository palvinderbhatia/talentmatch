import csv
import io
from pathlib import Path

import pytest

from talentmatch.sources import stackoverflow as so

COLUMNS = [
    "ResponseId",
    "Country",
    "Role",
    "Employment",
    "WorkExp",
    "Education",
    "OrgSize",
    "WorkSetting",
    "Currency",
    "Compensation",
    *so.TECH_COLUMNS,
]


def _row(**kw: str) -> dict[str, str]:
    row = dict.fromkeys(COLUMNS, "NA")
    row.update(kw)
    return row


def _write(path: Path, rows: list[dict[str, str]]) -> Path:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=COLUMNS)
    w.writeheader()
    w.writerows(rows)
    # the published file starts with a byte-order mark
    path.write_text("\ufeff" + buf.getvalue(), encoding="utf-8")
    return path


def test_parse_row_reads_fields_and_techs() -> None:
    r = so.parse_row(
        _row(
            ResponseId="7",
            Role="Developer, back-end",
            Employment="Employed",
            WorkExp="4",
            Currency="INR Indian rupee",
            Compensation="1800000",
            LanguagesHaveWorkedWith="Java;SQL",
            DatabasesHaveWorkedWith="PostgreSQL;SQL",
        )
    )
    assert r.role == "Developer, back-end"
    assert r.work_exp == 4
    assert r.comp_lpa == pytest.approx(18.0)
    assert r.techs == ("Java", "SQL", "PostgreSQL")  # de-duplicated, order kept
    assert r.education is None  # "NA" -> None


@pytest.mark.parametrize(
    ("currency", "amount", "expected"),
    [
        ("INR Indian rupee", "1200000", 1_200_000.0),
        ("USD United States dollar", "50000", None),  # only INR: no FX noise
        ("INR Indian rupee", "0", None),
        ("INR Indian rupee", "lots", None),
        ("NA", "NA", None),
    ],
)
def test_compensation_is_inr_only(currency: str, amount: str, expected: float | None) -> None:
    assert so.parse_row(_row(Currency=currency, Compensation=amount)).comp_inr == expected


def test_read_rows_filters_country_and_strips_bom(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "s.csv",
        [
            _row(ResponseId="1", Country="India", Role="Data engineer"),
            _row(ResponseId="2", Country="Germany", Role="Data engineer"),
        ],
    )
    rows = list(so.read_rows(path))
    assert [r.response_id for r in rows] == ["1"]


def test_urls_follow_archive_layout() -> None:
    assert so.base_url(2026).endswith("/packages/archive/2026")
    assert so.default_dir(2026).parts[-2:] == ("stackoverflow", "2026")


@pytest.mark.network
def test_download_verifies_checksum(tmp_path: Path) -> None:
    out = so.download(dest_dir=tmp_path)
    assert (out / "MANIFEST.json").exists()
