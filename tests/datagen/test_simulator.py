import hashlib
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from talentmatch.datagen.generator import GenConfig, Generator, World
from talentmatch.datagen.io import read_table, write_world
from talentmatch.datagen.priors import MarketPriors
from talentmatch.datagen.simulator import SimConfig, SimResult, Simulator, build_oracle, simulate
from talentmatch.schemas.entities import Application, InteractionEvent
from talentmatch.schemas.enums import ApplicationStatus, EventType
from talentmatch.taxonomy import Taxonomy

GEN = GenConfig(seed=11, n_companies=25, n_jobs=250, n_candidates=1500)
SIM = SimConfig(days=14)


@pytest.fixture(scope="module")
def world(market_priors: MarketPriors, taxonomy: Taxonomy) -> World:
    return Generator(market_priors, taxonomy, GEN).generate()


@pytest.fixture(scope="module")
def run_dir(world: World, tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("sim")
    write_world(world, out, inputs={})
    simulate(out, SIM)
    return out


@pytest.fixture(scope="module")
def events(run_dir: Path) -> list[InteractionEvent]:
    rows = pq.read_table(run_dir / "public" / "events.parquet").to_pylist()
    return [InteractionEvent.model_validate(r) for r in rows]  # the schema contract


@pytest.fixture(scope="module")
def applications(run_dir: Path) -> list[Application]:
    return read_table(run_dir / "public" / "applications.parquet", Application)


def test_all_event_kinds_occur(events: list[InteractionEvent]) -> None:
    kinds = Counter(e.event_type for e in events)
    for kind in (
        EventType.IMPRESSION,
        EventType.CLICK,
        EventType.APPLY,
        EventType.SHORTLIST,
        EventType.REJECT,
        EventType.INTERVIEW,
        EventType.OFFER,
    ):
        assert kinds[kind] > 0, kind


def test_events_are_in_the_window_and_jobs_live(
    events: list[InteractionEvent], world: World
) -> None:
    jobs = {j.job_id: j for j in world.jobs}
    end = GEN.as_of
    for e in events:
        if e.event_type is EventType.IMPRESSION:
            job = jobs[e.target_id]
            assert job.posted_at <= e.ts < job.expires_at  # never before posting or after expiry
            assert e.ts < end


def test_apply_follows_click_follows_impression(events: list[InteractionEvent]) -> None:
    seen: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for e in sorted(events, key=lambda e: e.ts):
        if e.actor_type.value != "candidate":
            continue
        key = (e.actor_id, e.target_id)
        req = e.context.request_id or ""
        if e.event_type is EventType.IMPRESSION:
            seen[req].add(key)
        elif e.event_type is EventType.CLICK:
            assert key in seen[req]
            seen[req + "#click"].add(key)
        elif e.event_type is EventType.APPLY:
            assert key in seen[req + "#click"]


def test_applications_match_apply_events(
    events: list[InteractionEvent], applications: list[Application]
) -> None:
    applies = {(e.actor_id, e.target_id) for e in events if e.event_type is EventType.APPLY}
    pairs = [(a.candidate_id, a.job_id) for a in applications]
    assert len(pairs) == len(set(pairs)) == len(applies)  # nobody applies twice
    assert set(pairs) == applies


def test_funnel_order_and_capacity(
    events: list[InteractionEvent], applications: list[Application], world: World
) -> None:
    stage = {
        EventType.PROFILE_VIEW: 1,
        EventType.SHORTLIST: 2,
        EventType.INTERVIEW: 3,
        EventType.OFFER: 4,
        EventType.HIRE: 5,
    }
    applied_at = {(a.candidate_id, a.job_id): a.applied_at for a in applications}
    last: dict[tuple[str, str], int] = {}
    for e in sorted(events, key=lambda e: e.ts):
        if e.actor_type.value != "recruiter":
            continue
        assert e.job_id is not None
        key = (e.target_id, e.job_id)
        assert e.ts >= applied_at[key]
        if e.event_type in stage:
            assert stage[e.event_type] > last.get(key, 0), (key, e.event_type)
            last[key] = stage[e.event_type]
    hires = Counter(a.job_id for a in applications if a.status is ApplicationStatus.HIRED)
    openings = {j.job_id: j.openings for j in world.jobs}
    assert all(n <= openings[jid] for jid, n in hires.items())


def test_application_status_matches_last_event(
    events: list[InteractionEvent], applications: list[Application]
) -> None:
    final = {
        EventType.PROFILE_VIEW: ApplicationStatus.VIEWED,
        EventType.SHORTLIST: ApplicationStatus.SHORTLISTED,
        EventType.INTERVIEW: ApplicationStatus.INTERVIEW,
        EventType.REJECT: ApplicationStatus.REJECTED,
        EventType.HIRE: ApplicationStatus.HIRED,
    }
    last: dict[tuple[str, str], EventType] = {}
    for e in sorted(events, key=lambda e: e.ts):
        if e.actor_type.value == "recruiter" and e.job_id:
            last[(e.target_id, e.job_id)] = e.event_type
    for a in applications:
        ev = last.get((a.candidate_id, a.job_id))
        if ev is None:
            assert a.status is ApplicationStatus.APPLIED
        elif ev is EventType.OFFER:
            assert a.status in (ApplicationStatus.OFFER, ApplicationStatus.WITHDRAWN)
        else:
            assert a.status is final[ev]


def test_impression_truth_lines_up(run_dir: Path, events: list[InteractionEvent]) -> None:
    truth = pq.read_table(run_dir / "oracle" / "impressions.parquet").to_pylist()
    impressions = [e for e in events if e.event_type is EventType.IMPRESSION]
    assert [t["event_id"] for t in truth] == [e.event_id for e in impressions]
    examined = {
        (e.context.request_id, e.context.position)
        for e, t in zip(impressions, truth, strict=True)
        if t["examined"]
    }
    for e in events:
        if e.event_type is EventType.CLICK:
            assert (e.context.request_id, e.context.position) in examined


def test_examination_follows_position_bias(run_dir: Path, events: list[InteractionEvent]) -> None:
    truth = pq.read_table(run_dir / "oracle" / "impressions.parquet").to_pylist()
    impressions = [e for e in events if e.event_type is EventType.IMPRESSION]
    by_pos: dict[int, list[bool]] = defaultdict(list)
    for e, t in zip(impressions, truth, strict=True):
        assert e.context.position is not None
        by_pos[e.context.position].append(t["examined"])
    for pos, flags in by_pos.items():
        if len(flags) > 500:
            expected = (1 / (pos + 1)) ** SIM.position_eta
            assert abs(sum(flags) / len(flags) - expected) < 0.05, pos


def test_relevance_policy_beats_random(run_dir: Path) -> None:
    import json

    report = json.loads((run_dir / "simulation.json").read_text())
    arms = report["by_arm"]

    def ctr(arm: str) -> float:
        return float(arms[arm]["click"]) / float(arms[arm]["impression"])

    assert ctr("role_match_v0") > ctr("random")


def test_simulation_is_deterministic(world: World, tmp_path: Path) -> None:
    oracle = build_oracle(world)
    digests = []
    for name in ("a", "b"):
        Simulator(world, oracle, SimConfig(days=3)).run(tmp_path / name)
        digests.append(
            hashlib.sha256((tmp_path / name / "public" / "events.parquet").read_bytes()).hexdigest()
        )
    assert digests[0] == digests[1]


def test_arms_are_stable_and_roughly_weighted(world: World) -> None:
    sim = Simulator(world, build_oracle(world), SIM)
    again = Simulator(world, build_oracle(world), SIM)
    assert sim.arm_of == again.arm_of
    share = Counter(sim.arm_of.values())["role_match_v0"] / len(sim.arm_of)
    assert 0.75 < share < 0.85


def test_config_validation(world: World) -> None:
    with pytest.raises(ValueError, match="sum to 1"):
        SimConfig(arms=(("random", 0.5),))
    with pytest.raises(ValueError, match=">= 1"):
        SimConfig(days=0)
    with pytest.raises(ValueError, match="without a policy"):
        Simulator(world, build_oracle(world), SimConfig(arms=(("bandit", 1.0),)))


def test_result_summary(world: World, tmp_path: Path) -> None:
    from talentmatch.datagen.simulator import summarize

    result: SimResult = Simulator(world, build_oracle(world), SimConfig(days=2)).run(tmp_path)
    lines = list(summarize(result))
    assert lines[0].startswith("events:")
    assert any("CTR by position" in line for line in lines)
