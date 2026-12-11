"""Behaviour simulator: turns the latent ground truth into logged interactions.

One simulated day at a time, over the window ``[as_of - days, as_of)``:

1. **Visits.** Each candidate visits ``Poisson(activity_rate / 7 · intent)`` times a day
   (never before their account exists).
2. **Feed.** The candidate's experiment arm picks a logging policy, which ranks ``k`` live
   jobs the candidate hasn't applied to or dismissed. One impression event per slot.
3. **Position bias.** The candidate examines slot ``r`` (0-based) with probability
   ``1 / (r + 1)^eta``. Unexamined impressions are still logged: the log can't tell
   "not seen" from "seen and not liked". The truth goes to ``oracle/impressions``.
4. **Choice.** Click with ``sigmoid(U_cand + click_shift)`` (plus a small rate of irrational
   clicks), apply with ``sigmoid(U_cand - apply_cost + intent_shift)``; some saves and
   dismisses.
5. **Recruiter funnel.** Each application schedules time-ordered steps on a queue:
   review -> shortlist (``sigmoid(U_rec)``) or reject -> interview (if the candidate
   responds) -> offer -> hire or decline. A job stops hiring when its openings are filled
   and leaves the feed.

Events are written to Parquet in daily row groups, so memory stays flat at any scale.
Randomness comes from one stream per simulated day (plus one per funnel step), so a run
is reproducible from the dataset seed and the simulation config.
"""

from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import math
import time
from collections import Counter
from collections.abc import Iterator, Mapping
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from enum import IntEnum
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from talentmatch.datagen.generator import SCALES, World
from talentmatch.datagen.io import default_dir, load_world, write_table
from talentmatch.datagen.policies import DEFAULT_ARMS, FeedContext, Policy, make_policies
from talentmatch.datagen.utility import Oracle, related_index, sigmoid
from talentmatch.schemas.entities import Application, Job
from talentmatch.schemas.enums import (
    ActorType,
    ApplicationStatus,
    EventType,
    Surface,
    TargetType,
)
from talentmatch.taxonomy import load_taxonomy

STREAM_SIM_DAY, STREAM_FUNNEL, STREAM_ARM = 11, 12, 13


@dataclass(frozen=True, slots=True)
class SimConfig:
    days: int = 30
    feed_size: int = 10
    position_eta: float = 1.0  # examination ~ 1 / rank^eta
    click_shift: float = -1.2  # calibrated to a 4-7% feed CTR
    irrational_click_rate: float = 0.01
    apply_cost: float = 1.5
    save_rate: float = 0.08  # of clicks that don't apply
    dismiss_rate: float = 0.04  # of examined, unclicked jobs the candidate dislikes
    review_rate: float = 0.85  # share of applications a recruiter ever opens
    review_delay_days: float = 2.0
    interview_delay_days: float = 4.0
    offer_shift: float = 0.5  # interviews reveal more; good candidates gain
    accept_shift: float = 1.0  # applicants already like the job
    arms: tuple[tuple[str, float], ...] = tuple(DEFAULT_ARMS.items())

    def __post_init__(self) -> None:
        if self.days < 1 or self.feed_size < 1:
            raise ValueError("days and feed_size must be >= 1")
        if not math.isclose(sum(w for _, w in self.arms), 1.0, abs_tol=1e-9):
            raise ValueError("arm weights must sum to 1")


# ----------------------------------------------------------------------------- event log
CONTEXT_TYPE = pa.struct(
    [
        ("surface", pa.string()),
        ("request_id", pa.string()),
        ("position", pa.int32()),
        ("model_version", pa.string()),
        ("experiment_arm", pa.string()),
    ]
)
EVENT_SCHEMA = pa.schema(
    [
        ("event_id", pa.string()),
        ("ts", pa.timestamp("us", tz="UTC")),
        ("actor_type", pa.string()),
        ("actor_id", pa.string()),
        ("event_type", pa.string()),
        ("target_type", pa.string()),
        ("target_id", pa.string()),
        ("job_id", pa.string()),
        ("context", CONTEXT_TYPE),
    ]
)
IMPRESSION_TRUTH_SCHEMA = pa.schema(
    [
        ("event_id", pa.string()),
        ("examined", pa.bool_()),
        ("examine_prob", pa.float32()),
        ("u_cand", pa.float32()),
    ]
)


@dataclass(frozen=True, slots=True)
class LogContext:
    """Serving context shared by the events of one request or one funnel."""

    surface: Surface
    request_id: str | None = None
    model_version: str | None = None
    experiment_arm: str | None = None


class EventLog:
    """Columnar buffer, flushed to Parquet as one row group per simulated day.

    Written column by column instead of as millions of validated objects: the explicit
    Arrow schema fixes the layout, and tests validate every row against
    :class:`InteractionEvent` on read.
    """

    def __init__(self, events_path: Path, truth_path: Path) -> None:
        events_path.parent.mkdir(parents=True, exist_ok=True)
        truth_path.parent.mkdir(parents=True, exist_ok=True)
        self._events = pq.ParquetWriter(events_path, EVENT_SCHEMA, compression="zstd")
        self._truth = pq.ParquetWriter(truth_path, IMPRESSION_TRUTH_SCHEMA, compression="zstd")
        self._cols: dict[str, list[object]] = _empty(EVENT_SCHEMA)
        self._tcols: dict[str, list[object]] = _empty(IMPRESSION_TRUTH_SCHEMA)
        self._next = 0
        self.counts: Counter[str] = Counter()

    def add(
        self,
        ts: datetime,
        event_type: EventType,
        actor_id: str,
        target_id: str,
        ctx: LogContext,
        *,
        job_id: str | None = None,
        position: int | None = None,
    ) -> str:
        self._next += 1
        event_id = f"evt_{self._next:010d}"
        recruiter = event_type in _RECRUITER_EVENTS
        c = self._cols
        c["event_id"].append(event_id)
        c["ts"].append(ts)
        c["actor_type"].append(ActorType.RECRUITER if recruiter else ActorType.CANDIDATE)
        c["actor_id"].append(actor_id)
        c["event_type"].append(event_type.value)
        c["target_type"].append(TargetType.CANDIDATE if recruiter else TargetType.JOB)
        c["target_id"].append(target_id)
        c["job_id"].append(job_id)
        c["context"].append(
            {
                "surface": ctx.surface.value,
                "request_id": ctx.request_id,
                "position": position,
                "model_version": ctx.model_version,
                "experiment_arm": ctx.experiment_arm,
            }
        )
        self.counts[event_type.value] += 1
        return event_id

    def add_truth(self, event_id: str, examined: bool, prob: float, u_cand: float) -> None:
        t = self._tcols
        t["event_id"].append(event_id)
        t["examined"].append(examined)
        t["examine_prob"].append(prob)
        t["u_cand"].append(u_cand)

    def flush(self) -> None:
        if self._cols["event_id"]:
            self._events.write_table(pa.table(self._cols, schema=EVENT_SCHEMA))
            self._cols = _empty(EVENT_SCHEMA)
        if self._tcols["event_id"]:
            self._truth.write_table(pa.table(self._tcols, schema=IMPRESSION_TRUTH_SCHEMA))
            self._tcols = _empty(IMPRESSION_TRUTH_SCHEMA)

    def close(self) -> None:
        self.flush()
        self._events.close()
        self._truth.close()


def _empty(schema: pa.Schema) -> dict[str, list[object]]:
    return {name: [] for name in schema.names}


_RECRUITER_EVENTS = frozenset(
    {
        EventType.PROFILE_VIEW,
        EventType.SHORTLIST,
        EventType.REJECT,
        EventType.INTERVIEW,
        EventType.OFFER,
        EventType.HIRE,
    }
)
FUNNEL_CTX = LogContext(surface=Surface.APPLICANT_LIST)


# ----------------------------------------------------------------------------- funnel
class Step(IntEnum):
    REVIEW = 0
    INTERVIEW = 1
    OFFER = 2


@dataclass
class _App:
    application_id: str
    candidate_id: str
    job_id: str
    applied_at: datetime
    status: ApplicationStatus = ApplicationStatus.APPLIED
    updated_at: datetime | None = None

    @property
    def index(self) -> int:
        return int(self.application_id.removeprefix("app_"))

    def move(self, status: ApplicationStatus, ts: datetime) -> None:
        self.status = status
        self.updated_at = ts


@dataclass
class _State:
    """Mutable state of one simulation run."""

    log: EventLog
    apply_counts: Counter[str] = field(default_factory=Counter)
    hires: Counter[str] = field(default_factory=Counter)
    filled: set[str] = field(default_factory=set)
    exclude: dict[str, set[str]] = field(default_factory=dict)
    apps: dict[tuple[str, str], _App] = field(default_factory=dict)
    queue: list[tuple[datetime, int, int, tuple[str, str]]] = field(default_factory=list)
    by_arm: dict[str, Counter[str]] = field(default_factory=dict)
    imp_pos: list[int] = field(default_factory=list)
    click_pos: list[int] = field(default_factory=list)
    tie: int = 0

    def schedule(self, due: datetime, step: Step, key: tuple[str, str]) -> None:
        self.tie += 1  # FIFO among equal timestamps keeps the queue deterministic
        heapq.heappush(self.queue, (due, self.tie, int(step), key))


@dataclass
class SimResult:
    applications: list[Application]
    counts: dict[str, int]
    by_arm: dict[str, dict[str, int]]
    clicks_by_position: list[int]
    impressions_by_position: list[int]
    filled_jobs: int
    elapsed_s: float = 0.0
    config: dict[str, object] = field(default_factory=dict)


# ----------------------------------------------------------------------------- simulator
class Simulator:
    def __init__(
        self,
        world: World,
        oracle: Oracle,
        config: SimConfig | None = None,
        policies: Mapping[str, Policy] | None = None,
    ) -> None:
        self.world = world
        self.oracle = oracle
        self.cfg = config or SimConfig()
        self.policies = dict(policies or make_policies())
        unknown = {name for name, _ in self.cfg.arms} - set(self.policies)
        if unknown:
            raise ValueError(f"arms without a policy: {sorted(unknown)}")
        self.seed = world.config.seed
        self.end = world.config.as_of
        self.start = self.end - timedelta(days=self.cfg.days)
        self.jobs_by_id = {j.job_id: j for j in world.jobs}
        self.arm_of = self._assign_arms()
        self._examine = [
            (1.0 / (r + 1)) ** self.cfg.position_eta for r in range(self.cfg.feed_size)
        ]

    def _assign_arms(self) -> dict[str, str]:
        """Stable hash-based bucketing, as an experimentation platform would do it."""
        names = [n for n, _ in self.cfg.arms]
        cum = np.cumsum([w for _, w in self.cfg.arms])
        out = {}
        for c in self.world.candidates:
            h = hashlib.blake2b(f"{self.seed}|arm|{c.candidate_id}".encode(), digest_size=8)
            u = int.from_bytes(h.digest(), "big") / 2**64
            i = min(int(np.searchsorted(cum, u, side="right")), len(names) - 1)
            out[c.candidate_id] = names[i]
        return out

    def _rng(self, stream: int, *index: int) -> np.random.Generator:
        return np.random.default_rng([self.seed, stream, *index])

    def _live_all_day(self, day_start: datetime, filled: set[str]) -> list[Job]:
        """Jobs live for the whole day. Like a nightly-refreshed index, a job posted at
        3 pm enters feeds the next morning, and one expiring at noon has already left."""
        day_end = day_start + timedelta(days=1)
        return [
            j
            for j in self.world.jobs
            if j.posted_at <= day_start and day_end <= j.expires_at and j.job_id not in filled
        ]

    # ------------------------------------------------------------------ main loop
    def run(self, out_dir: Path) -> SimResult:
        started = time.perf_counter()
        cfg = self.cfg
        st = _State(
            log=EventLog(
                out_dir / "public" / "events.parquet", out_dir / "oracle" / "impressions.parquet"
            ),
            by_arm={name: Counter() for name, _ in cfg.arms},
            imp_pos=[0] * cfg.feed_size,
            click_pos=[0] * cfg.feed_size,
        )
        cands = self.world.candidates
        latents = self.oracle.candidate_latents
        visit_rate = np.array(
            [
                latents[c.candidate_id].activity_rate / 7 * latents[c.candidate_id].seeking_intent
                for c in cands
            ]
        )
        for day in range(cfg.days):
            day_start = self.start + timedelta(days=day)
            self._run_funnel(st, until=day_start)
            ctx = FeedContext.build(self._live_all_day(day_start, st.filled), st.apply_counts)
            rng = self._rng(STREAM_SIM_DAY, day)
            visits = rng.poisson(visit_rate)
            sessions = [
                (day_start + timedelta(seconds=float(rng.uniform(0, 86_400))), int(idx))
                for idx in np.flatnonzero(visits)
                for _ in range(int(visits[idx]))
            ]
            sessions.sort()
            for n, (ts, idx) in enumerate(sessions):
                if cands[idx].created_at <= ts:
                    self._session(st, ctx, rng, ts, idx, f"req_{day:03d}_{n:07d}")
            st.log.flush()
        self._run_funnel(st, until=self.end)
        st.log.close()

        applications = [
            Application(
                application_id=a.application_id,
                candidate_id=a.candidate_id,
                job_id=a.job_id,
                status=a.status,
                applied_at=a.applied_at,
                updated_at=a.updated_at or a.applied_at,
            )
            for a in st.apps.values()
        ]
        return SimResult(
            applications=applications,
            counts=dict(st.log.counts),
            by_arm={arm: dict(c) for arm, c in st.by_arm.items()},
            clicks_by_position=st.click_pos,
            impressions_by_position=st.imp_pos,
            filled_jobs=len(st.filled),
            elapsed_s=round(time.perf_counter() - started, 1),
            config=dict(asdict(cfg)),
        )

    def _session(
        self,
        st: _State,
        ctx: FeedContext,
        rng: np.random.Generator,
        ts: datetime,
        idx: int,
        request_id: str,
    ) -> None:
        """One feed visit: rank, log impressions, then examine / click / apply."""
        cfg = self.cfg
        c = self.world.candidates[idx]
        cid = c.candidate_id
        arm = self.arm_of[cid]
        policy = self.policies[arm]
        excl = st.exclude.setdefault(cid, set())
        # Safety net: the daily pool already holds only jobs live all day, and jobs that
        # fill up during the day leave immediately.
        feed = [
            j
            for j in policy.rank(c, ctx, cfg.feed_size, excl, rng)
            if j.job_id not in st.filled and j.posted_at <= ts < j.expires_at
        ]
        lc = LogContext(Surface.CANDIDATE_FEED, request_id, policy.name, arm)
        stats = st.by_arm[arm]
        stats["requests"] += 1
        intent = self.oracle.candidate_latents[cid].seeking_intent
        for pos, job in enumerate(feed):
            jid = job.job_id
            t = ts + timedelta(seconds=pos)
            u = self.oracle.candidate_utility(cid, jid)
            eid = st.log.add(t, EventType.IMPRESSION, cid, jid, lc, position=pos)
            examined = bool(rng.random() < self._examine[pos])
            st.log.add_truth(eid, examined, self._examine[pos], u)
            st.imp_pos[pos] += 1
            stats["impression"] += 1
            if not examined:
                continue
            click = rng.random() < sigmoid(u + cfg.click_shift)
            if not click and rng.random() < cfg.irrational_click_rate:
                click = True
            if not click:
                if u < -2.0 and rng.random() < cfg.dismiss_rate:
                    st.log.add(t, EventType.DISMISS, cid, jid, lc, position=pos)
                    excl.add(jid)
                continue
            t += timedelta(seconds=float(rng.uniform(5, 120)))
            st.log.add(t, EventType.CLICK, cid, jid, lc, position=pos)
            st.click_pos[pos] += 1
            stats["click"] += 1
            if rng.random() < sigmoid(u - cfg.apply_cost + 2.0 * (intent - 0.5)):
                t += timedelta(seconds=float(rng.uniform(60, 900)))
                st.log.add(t, EventType.APPLY, cid, jid, lc, position=pos)
                stats["apply"] += 1
                st.apply_counts[jid] += 1
                excl.add(jid)
                app = _App(f"app_{len(st.apps) + 1:09d}", cid, jid, t, updated_at=t)
                st.apps[(cid, jid)] = app
                if rng.random() < cfg.review_rate:
                    delay = timedelta(days=float(rng.exponential(cfg.review_delay_days)))
                    st.schedule(t + delay, Step.REVIEW, (cid, jid))
            elif rng.random() < cfg.save_rate:
                st.log.add(t, EventType.SAVE, cid, jid, lc, position=pos)

    # ------------------------------------------------------------------ funnel
    def _run_funnel(self, st: _State, until: datetime) -> None:
        while st.queue and st.queue[0][0] < until:
            ts, _, step, key = heapq.heappop(st.queue)
            app = st.apps[key]
            rng = self._rng(STREAM_FUNNEL, app.index, step)
            nxt = self._funnel_step(Step(step), app, ts, rng, st)
            if nxt is not None:
                st.schedule(nxt[0], nxt[1], key)

    def _funnel_step(
        self, step: Step, app: _App, ts: datetime, rng: np.random.Generator, st: _State
    ) -> tuple[datetime, Step] | None:
        """Apply one funnel step at ``ts``; return the next step to schedule, if any."""
        cfg = self.cfg
        cid, jid = app.candidate_id, app.job_id
        rec = self.jobs_by_id[jid].recruiter_id
        log = st.log

        def emit(t: datetime, event: EventType, status: ApplicationStatus) -> None:
            log.add(t, event, rec, cid, FUNNEL_CTX, job_id=jid)
            app.move(status, t)

        if jid in st.filled:  # the job filled while this application waited
            emit(ts, EventType.REJECT, ApplicationStatus.REJECTED)
            return None
        u_rec = self.oracle.recruiter_utility(jid, cid)
        if step is Step.REVIEW:
            emit(ts, EventType.PROFILE_VIEW, ApplicationStatus.VIEWED)
            t = ts + timedelta(minutes=float(rng.uniform(1, 60)))
            if rng.random() >= sigmoid(u_rec):
                emit(t, EventType.REJECT, ApplicationStatus.REJECTED)
                return None
            emit(t, EventType.SHORTLIST, ApplicationStatus.SHORTLISTED)
            if rng.random() >= self.oracle.candidate_latents[cid].responsiveness:
                return None  # the candidate never replies; the application goes stale
            delay = timedelta(days=float(1 + rng.exponential(cfg.interview_delay_days)))
            return t + delay, Step.INTERVIEW
        if step is Step.INTERVIEW:
            emit(ts, EventType.INTERVIEW, ApplicationStatus.INTERVIEW)
            return ts + timedelta(days=float(1 + rng.exponential(2.0))), Step.OFFER
        # Step.OFFER: interviews reveal more, so strong candidates gain (offer_shift)
        if rng.random() >= sigmoid(u_rec + cfg.offer_shift):
            emit(ts, EventType.REJECT, ApplicationStatus.REJECTED)
            return None
        emit(ts, EventType.OFFER, ApplicationStatus.OFFER)
        t = ts + timedelta(days=float(rng.uniform(1, 5)))
        if rng.random() < sigmoid(self.oracle.candidate_utility(cid, jid) + cfg.accept_shift):
            emit(t, EventType.HIRE, ApplicationStatus.HIRED)
            st.hires[jid] += 1
            if st.hires[jid] >= self.jobs_by_id[jid].openings:
                st.filled.add(jid)
        else:
            app.move(ApplicationStatus.WITHDRAWN, t)  # the candidate declined the offer
        return None


# ----------------------------------------------------------------------------- cli
def build_oracle(world: World) -> Oracle:
    taxonomy = load_taxonomy()
    return Oracle(
        seed=world.config.seed,
        candidates={c.candidate_id: c for c in world.candidates},
        candidate_latents={c.candidate_id: c for c in world.candidate_latents},
        jobs={j.job_id: j for j in world.jobs},
        job_latents={j.job_id: j for j in world.job_latents},
        companies={c.company_id: c for c in world.companies},
        related=related_index({s.id: list(s.related) for s in taxonomy.skills}),
    )


def simulate(out_dir: Path, config: SimConfig | None = None) -> SimResult:
    world = load_world(out_dir)
    result = Simulator(world, build_oracle(world), config).run(out_dir)
    write_table(result.applications, out_dir / "public" / "applications.parquet")
    report = {k: v for k, v in asdict(result).items() if k != "applications"}
    report["n_applications"] = len(result.applications)
    report["status_counts"] = dict(Counter(a.status.value for a in result.applications))
    (out_dir / "simulation.json").write_text(json.dumps(report, indent=2, default=str) + "\n")
    return result


def summarize(result: SimResult) -> Iterator[str]:
    c = result.counts
    yield f"events: {sum(c.values()):,} ({', '.join(f'{k} {v:,}' for k, v in sorted(c.items()))})"
    for arm, a in result.by_arm.items():
        imp = max(a.get("impression", 0), 1)
        clicks = max(a.get("click", 0), 1)
        yield (
            f"  {arm:14s} requests {a.get('requests', 0):>8,}  CTR {a.get('click', 0) / imp:6.2%}  "
            f"apply/click {a.get('apply', 0) / clicks:6.2%}"
        )
    pairs = zip(result.clicks_by_position, result.impressions_by_position, strict=True)
    ctr = [k / max(i, 1) for k, i in pairs]
    yield "CTR by position: " + " ".join(f"{x:.3f}" for x in ctr)
    statuses = Counter(a.status.value for a in result.applications)
    yield (
        f"applications {len(result.applications):,}: {dict(statuses)}; "
        f"jobs filled {result.filled_jobs:,}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulate candidate and recruiter behaviour")
    parser.add_argument("--scale", choices=sorted(SCALES), default="small")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dir", type=Path, default=None, help="dataset directory")
    parser.add_argument("--days", type=int, default=30)
    args = parser.parse_args()
    out_dir = args.dir or default_dir(args.scale, args.seed)
    result = simulate(out_dir, SimConfig(days=args.days))
    for line in summarize(result):
        print(line)
    print(f"written to {out_dir} in {result.elapsed_s}s")


if __name__ == "__main__":
    main()
