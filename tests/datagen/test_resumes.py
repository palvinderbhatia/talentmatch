from collections import Counter
from datetime import date
from pathlib import Path

import pytest

from talentmatch.datagen.generator import GenConfig, Generator, World
from talentmatch.datagen.io import read_table, write_world
from talentmatch.datagen.priors import MarketPriors
from talentmatch.datagen.resumes import (
    HEADINGS,
    IMPACT,
    LEARNING,
    VERBS,
    WORK_OBJECTS,
    ResumeAnnotation,
    ResumeDocument,
    ResumeGenerator,
    _add_months,
    generate_resumes,
)
from talentmatch.schemas.enums import RoleFamily
from talentmatch.taxonomy import SkillMatcher, Taxonomy

GEN = GenConfig(seed=5, n_companies=15, n_jobs=40, n_candidates=800)


@pytest.fixture(scope="module")
def world(market_priors: MarketPriors, taxonomy: Taxonomy) -> World:
    return Generator(market_priors, taxonomy, GEN).generate()


@pytest.fixture(scope="module")
def resumes(
    world: World, tmp_path_factory: pytest.TempPathFactory
) -> tuple[Path, list[ResumeDocument], list[ResumeAnnotation]]:
    out = tmp_path_factory.mktemp("resumes")
    write_world(world, out, inputs={})
    docs, notes = generate_resumes(out)
    return out, docs, notes


def test_spans_point_at_their_surface(
    resumes: tuple[Path, list[ResumeDocument], list[ResumeAnnotation]],
) -> None:
    _, docs, notes = resumes
    for d, a in zip(docs, notes, strict=True):
        assert d.doc_id == a.doc_id
        for m in a.mentions:
            assert d.text[m.start : m.end] == m.surface


def test_every_claimed_skill_is_in_the_text(
    resumes: tuple[Path, list[ResumeDocument], list[ResumeAnnotation]], world: World
) -> None:
    _, _, notes = resumes
    for cand, a in zip(world.candidates, notes, strict=True):
        assert set(a.claimed_skill_ids) == cand.skill_ids
        assert {m.skill_id for m in a.mentions if m.claimed} == cand.skill_ids


def test_traps_are_never_claimed(
    resumes: tuple[Path, list[ResumeDocument], list[ResumeAnnotation]],
) -> None:
    _, _, notes = resumes
    traps = [(a, m) for a in notes for m in a.mentions if not m.claimed]
    assert traps, "expected some 'currently learning X' traps"
    for a, m in traps:
        assert m.skill_id not in a.claimed_skill_ids
        assert m.section == "other"


def test_template_mix_and_freshers(
    resumes: tuple[Path, list[ResumeDocument], list[ResumeAnnotation]], world: World
) -> None:
    _, docs, _ = resumes
    assert set(Counter(d.template for d in docs)) == {"naukri", "classic", "compact", "fresher"}
    for cand, d in zip(world.candidates, docs, strict=True):
        assert (d.template == "fresher") == (cand.total_experience_years < 1)


def test_pii_appears_only_in_the_document(
    resumes: tuple[Path, list[ResumeDocument], list[ResumeAnnotation]], world: World
) -> None:
    _, docs, _ = resumes
    for pii, d in zip(world.candidate_pii, docs, strict=True):
        assert d.text.startswith(pii.full_name)
        assert pii.email in d.text
    assert "full_name" not in ResumeAnnotation.model_fields


def test_naukri_details_match_the_profile(
    resumes: tuple[Path, list[ResumeDocument], list[ResumeAnnotation]], world: World
) -> None:
    _, docs, notes = resumes
    for cand, d, a in zip(world.candidates, docs, notes, strict=True):
        if d.template != "naukri":
            continue
        assert a.stated_expected_ctc_lpa == cand.expected_ctc_lpa
        assert a.stated_notice_period_days == int(cand.notice_period)
        assert f"Expected CTC: {cand.expected_ctc_lpa:g} LPA" in d.text


def test_work_history_adds_up(
    resumes: tuple[Path, list[ResumeDocument], list[ResumeAnnotation]], world: World
) -> None:
    _, _, notes = resumes
    as_of = GEN.as_of.date()
    for cand, a in zip(world.candidates, notes, strict=True):
        months = 0
        for job in a.work_history:
            end = job.end or as_of
            assert job.start < end
            months += (end.year - job.start.year) * 12 + end.month - job.start.month
        expected = round(cand.total_experience_years * 12)
        assert months == (expected if expected >= 3 else 0), cand.candidate_id
        current = [j for j in a.work_history if j.end is None]
        assert len(current) <= 1
        if current:
            assert cand.current_ctc_lpa is not None


def test_resumes_are_deterministic(world: World, taxonomy: Taxonomy) -> None:
    gen = ResumeGenerator(taxonomy, world.companies, GEN.seed, GEN.as_of.date())
    a = gen.generate(3, world.candidates[2], world.candidate_pii[2], ["python"])
    b = gen.generate(3, world.candidates[2], world.candidate_pii[2], ["python"])
    assert a == b


def test_written_tables_round_trip(
    resumes: tuple[Path, list[ResumeDocument], list[ResumeAnnotation]],
) -> None:
    out, docs, notes = resumes
    assert read_table(out / "documents" / "resumes.parquet", ResumeDocument) == docs
    assert read_table(out / "oracle" / "resume_annotations.parquet", ResumeAnnotation) == notes


def test_template_text_names_no_skills(matcher: SkillMatcher) -> None:
    """Boilerplate must be skill-neutral, or the text would claim skills the key doesn't list."""
    texts = [o for objs in WORK_OBJECTS.values() for o in objs]
    texts += list(VERBS) + [i.format(n=10) for i in IMPACT]
    texts += [h for hs in HEADINGS.values() for h in hs] + [line.format(s="") for line in LEARNING]
    leaks = {t: matcher.extract_ids(t) for t in texts if matcher.extract_ids(t)}
    assert not leaks
    assert set(WORK_OBJECTS) == set(RoleFamily)


def test_dictionary_matcher_baseline(
    resumes: tuple[Path, list[ResumeDocument], list[ResumeAnnotation]], matcher: SkillMatcher
) -> None:
    """The Phase 3 baseline: high recall; precision lost to traps, titles and degrees."""
    _, docs, notes = resumes
    tp = fp = fn = 0
    for d, a in zip(docs, notes, strict=True):
        got, gold = set(matcher.extract_ids(d.text)), set(a.claimed_skill_ids)
        tp, fp, fn = tp + len(got & gold), fp + len(got - gold), fn + len(gold - got)
    assert tp / (tp + fn) > 0.97
    assert 0.85 < tp / (tp + fp) < 0.995


def test_add_months() -> None:
    assert _add_months(date(2026, 12, 1), 1) == date(2027, 1, 1)
    assert _add_months(date(2026, 1, 15), -13) == date(2024, 12, 1)
