"""Download and read the Stack Overflow Developer Survey (India subset).

Source: https://survey.stackoverflow.co/ (files are published in the StackExchange/Survey
GitHub repository and stored with Git LFS).
License: Open Database License (ODbL) 1.0; cell contents under DbCL 1.0.
Attribution: "Stack Overflow Developer Survey, Stack Exchange Inc."

We only use aggregate statistics from this survey (see :mod:`talentmatch.datagen.priors`).
The raw file stays in ``data/raw/`` and is never committed.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from talentmatch.paths import RAW_DIR
from talentmatch.sources.onet import _fetch

SURVEY_YEAR = 2026
LICENSE = "ODbL-1.0"
ATTRIBUTION = f"Stack Overflow Developer Survey {SURVEY_YEAR}, Stack Exchange Inc. (ODbL 1.0)"
# Git LFS object ids of the published files. Pinning them makes the download verifiable
# and the fitted priors reproducible: a silently re-published file fails loudly.
FILES: dict[str, str | None] = {
    "survey_results_public.csv": "ad520b4d5d71f240141e63f0d6f81a3b1898cbdc69efe9ea985496533b15fc2c",
    "survey_results_schema.csv": None,
}
COUNTRY = "India"
NA = {"", "NA"}

# Multi-select technology columns we read. IDE, community and LLM-vendor columns are skipped:
# they describe tooling habits, not skills a recruiter would screen for.
TECH_COLUMNS = (
    "LanguagesHaveWorkedWith",
    "DatabasesHaveWorkedWith",
    "CloudPlatHaveWorkedWith",
    "WebFrameworkHaveWorkedWith",
    "CodeTestHaveWorkedWith",
    "AIOrchHaveWorkedWith",
    "SecOpsHaveWorkedWith",
    "DevIDEHaveWorkedWith",  # only for Android Studio / Xcode, which imply a mobile platform
)


def base_url(year: int = SURVEY_YEAR) -> str:
    return (
        "https://media.githubusercontent.com/media/StackExchange/Survey/main/"
        f"packages/archive/{year}"
    )


def default_dir(year: int = SURVEY_YEAR) -> Path:
    return RAW_DIR / "stackoverflow" / str(year)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(year: int = SURVEY_YEAR, dest_dir: Path | None = None) -> Path:
    """Download the survey files, verify pinned checksums and write a MANIFEST.json."""
    dest_dir = dest_dir or default_dir(year)
    dest_dir.mkdir(parents=True, exist_ok=True)
    files: dict[str, dict[str, object]] = {}
    for name, expected in FILES.items():
        url = f"{base_url(year)}/{name}"
        path = dest_dir / name
        if not (path.exists() and expected and _sha256(path) == expected):
            _fetch(url, path, timeout=300.0)
        digest = _sha256(path)
        if expected and year == SURVEY_YEAR and digest != expected:
            path.unlink()
            raise ValueError(f"{name}: sha256 {digest} != pinned {expected}")
        files[name] = {"url": url, "sha256": digest, "bytes": path.stat().st_size}
    manifest = {
        "source": "Stack Overflow Developer Survey",
        "version": str(year),
        "license": LICENSE,
        "attribution": ATTRIBUTION,
        "downloaded_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "files": files,
    }
    (dest_dir / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return dest_dir


# ----------------------------------------------------------------------------- reading
@dataclass(frozen=True, slots=True)
class SurveyRow:
    """The fields of one India respondent that the priors use. ``None`` means not answered."""

    response_id: str
    role: str | None
    employment: str | None
    work_exp: int | None  # years working professionally
    education: str | None
    org_size: str | None
    work_setting: str | None
    comp_inr: float | None  # annual total compensation in INR (rows paid in INR only)
    techs: tuple[str, ...]  # raw technology names across TECH_COLUMNS

    @property
    def comp_lpa(self) -> float | None:
        return None if self.comp_inr is None else self.comp_inr / 100_000


def _opt(value: str | None) -> str | None:
    if value is None:
        return None
    value = value.strip()
    return None if value in NA else value


def _opt_int(value: str | None) -> int | None:
    v = _opt(value)
    if v is None:
        return None
    try:
        return int(float(v))
    except ValueError:
        return None


def _comp_inr(row: dict[str, str]) -> float | None:
    """Compensation only when stated in INR, so no currency conversion noise enters the model."""
    currency = _opt(row.get("Currency")) or ""
    amount = _opt(row.get("Compensation"))
    if not currency.startswith("INR") or amount is None:
        return None
    try:
        value = float(amount)
    except ValueError:
        return None
    return value if value > 0 else None


def parse_row(row: dict[str, str]) -> SurveyRow:
    techs: list[str] = []
    for col in TECH_COLUMNS:
        raw = _opt(row.get(col))
        if raw:
            techs.extend(t.strip() for t in raw.split(";") if t.strip())
    return SurveyRow(
        response_id=row.get("ResponseId", "").strip(),
        role=_opt(row.get("Role")),
        employment=_opt(row.get("Employment")),
        work_exp=_opt_int(row.get("WorkExp")),
        education=_opt(row.get("Education")),
        org_size=_opt(row.get("OrgSize")),
        work_setting=_opt(row.get("WorkSetting")),
        comp_inr=_comp_inr(row),
        techs=tuple(dict.fromkeys(techs)),
    )


def read_rows(path: Path, country: str = COUNTRY) -> Iterator[SurveyRow]:
    csv.field_size_limit(sys.maxsize)
    # utf-8-sig: the published file starts with a byte-order mark before "ResponseId"
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row.get("Country") == country:
                yield parse_row(row)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download the Stack Overflow survey")
    parser.add_argument("--year", type=int, default=SURVEY_YEAR)
    parser.add_argument("--dest", type=Path, default=None)
    args = parser.parse_args()
    out = download(args.year, args.dest)
    print(f"Stack Overflow survey {args.year} downloaded to {out}")


if __name__ == "__main__":
    main()
