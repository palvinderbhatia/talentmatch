"""Download and read the O*NET database files we use.

Source: O*NET Resource Center, https://www.onetcenter.org/database.html
License: Creative Commons Attribution 4.0. Attribution text: see ``ATTRIBUTION``.
In O*NET 31.0 the former "Technology Skills" file is published as "Software Skills".
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
import urllib.request
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from talentmatch.paths import RAW_DIR

ONET_VERSION = "31.0"
FILES = ("software_skills.csv", "occupation_data.csv")
ATTRIBUTION = (
    f"This product includes information from the O*NET {ONET_VERSION} Database by the "
    "U.S. Department of Labor, Employment and Training Administration (USDOL/ETA). "
    "Used under the CC BY 4.0 license. O*NET is a trademark of USDOL/ETA."
)


def base_url(version: str) -> str:
    return f"https://www.onetcenter.org/dl_files/database/db_{version.replace('.', '_')}_csv"


def default_dir(version: str = ONET_VERSION) -> Path:
    return RAW_DIR / "onet" / version


def _fetch(url: str, dest: Path, *, retries: int = 3, timeout: float = 60.0) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": "talentmatch-data/0.1"})
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as resp:
                data = resp.read()
            tmp = dest.with_suffix(dest.suffix + ".part")
            tmp.write_bytes(data)
            tmp.replace(dest)  # atomic: never leave a half-written file behind
            return
        except OSError:
            if attempt == retries:
                raise
            time.sleep(2**attempt)


def download(version: str = ONET_VERSION, dest_dir: Path | None = None) -> Path:
    """Download the files and write a MANIFEST.json with checksums (data lineage)."""
    dest_dir = dest_dir or default_dir(version)
    dest_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, object] = {
        "source": "O*NET Resource Center",
        "version": version,
        "license": "CC BY 4.0",
        "attribution": ATTRIBUTION,
        "downloaded_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "files": {},
    }
    files: dict[str, dict[str, object]] = {}
    for name in FILES:
        url = f"{base_url(version)}/{name}"
        path = dest_dir / name
        _fetch(url, path)
        files[name] = {
            "url": url,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "bytes": path.stat().st_size,
        }
    manifest["files"] = files
    (dest_dir / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return dest_dir


@dataclass(frozen=True, slots=True)
class SoftwareSkillRow:
    soc_code: str
    occupation: str
    example: str  # "Workplace Example", e.g. "Oracle Java"
    element: str  # commodity category, e.g. "Object or component oriented development software"
    hot_technology: bool
    in_demand: bool


def read_software_skills(path: Path) -> Iterator[SoftwareSkillRow]:
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            yield SoftwareSkillRow(
                soc_code=row["O*NET-SOC Code"],
                occupation=row["Title"],
                example=row["Workplace Example"].strip(),
                element=row["Element Name"].strip(),
                hot_technology=row["Hot Technology"] == "Y",
                in_demand=row["In Demand"] == "Y",
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Download O*NET database files")
    parser.add_argument("--version", default=ONET_VERSION)
    parser.add_argument("--dest", type=Path, default=None)
    args = parser.parse_args()
    out = download(args.version, args.dest)
    print(f"O*NET {args.version} downloaded to {out}")


if __name__ == "__main__":
    main()
