import itertools

import pytest

from talentmatch.schemas.enums import City, NoticePeriod, Seniority


@pytest.mark.parametrize(
    ("years", "expected"),
    [
        (0, Seniority.FRESHER),
        (0.99, Seniority.FRESHER),
        (1, Seniority.JUNIOR),
        (2.9, Seniority.JUNIOR),
        (3, Seniority.MID),
        (6, Seniority.SENIOR),
        (10, Seniority.LEAD),
        (25, Seniority.LEAD),
    ],
)
def test_seniority_from_years(years: float, expected: Seniority) -> None:
    assert Seniority.from_years(years) is expected


def test_seniority_rejects_negative() -> None:
    with pytest.raises(ValueError, match=">= 0"):
        Seniority.from_years(-1)


def test_seniority_bands_are_contiguous() -> None:
    ordered = [Seniority.FRESHER, Seniority.JUNIOR, Seniority.MID, Seniority.SENIOR, Seniority.LEAD]
    for lower, upper in itertools.pairwise(ordered):
        assert lower.experience_band[1] == upper.experience_band[0]


def test_ncr_cities_share_metro() -> None:
    assert City.NOIDA.metro == City.GURUGRAM.metro == City.DELHI.metro == "ncr"
    assert City.PUNE.metro == "pune"


def test_notice_period_serializes_as_days() -> None:
    assert int(NoticePeriod.DAYS_90) == 90
