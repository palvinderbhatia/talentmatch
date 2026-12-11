"""Synthetic resume text with a gold answer key.

Each resume renders a candidate's *observed* profile (what they claim), because that is
what a parser should recover. The text is assembled piece by piece, so the exact character
span of every skill mention is known: that is the answer key for parser evaluation.

Realism, all seeded per candidate:

* Four layouts: ``naukri`` (Key Skills + Personal Details with CTC and notice period),
  ``classic`` (grouped technical skills), ``compact`` (pipe-separated, terse) and
  ``fresher`` (objective, projects, internship). Section order and headings vary.
* Skill names are written the way people write them: display names, taxonomy aliases
  ("ReactJS", "k8s"), varied casing. Some skills appear only inside experience bullets.
* Occasional typos, in prose and (rarely) in skill names.
* Traps: "currently learning X" lines mention a skill the candidate does *not* claim.
  A dictionary matcher counts these; a good parser shouldn't.

Resumes contain names and emails, so they go to ``documents/``. The answer key goes to
``oracle/``: parsers must never see it.
"""

from __future__ import annotations

import argparse
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
from pydantic import Field

from talentmatch.datagen.generator import SCALES, title_for
from talentmatch.datagen.io import default_dir, load_world, write_table
from talentmatch.schemas.entities import (
    Candidate,
    CandidateId,
    CandidatePII,
    Company,
    Lpa,
    SkillId,
    Years,
    _Record,
)
from talentmatch.schemas.enums import EducationLevel, RoleFamily, Seniority, SkillCategory
from talentmatch.taxonomy import Skill, Taxonomy, load_taxonomy

STREAM_RESUME = 5  # per-candidate random stream (see generator.py for 1-4)

Template = Literal["naukri", "classic", "compact", "fresher"]
Section = Literal["summary", "skills", "experience", "projects", "education", "details", "other"]


# ----------------------------------------------------------------------------- records
class SkillMention(_Record):
    """One occurrence of a skill in the text. ``text[start:end] == surface``."""

    skill_id: SkillId
    start: Annotated[int, Field(ge=0)]
    end: Annotated[int, Field(gt=0)]
    surface: str
    section: Section
    claimed: bool  # False for traps such as "currently learning X"
    typo: bool = False


class WorkEntry(_Record):
    company: str
    title: str
    start: date
    end: date | None  # None = current job


class ResumeDocument(_Record):
    doc_id: str
    candidate_id: CandidateId
    template: Template
    text: str


class ResumeAnnotation(_Record):
    """Gold labels for one resume: what a perfect parser would extract."""

    doc_id: str
    candidate_id: CandidateId
    claimed_skill_ids: list[SkillId]
    mentions: list[SkillMention]
    stated_total_experience_years: Years | None
    stated_current_ctc_lpa: Lpa | None
    stated_expected_ctc_lpa: Lpa | None
    stated_notice_period_days: int | None
    work_history: list[WorkEntry]


# ----------------------------------------------------------------------------- vocab
HEADINGS: dict[Section, tuple[str, ...]] = {
    "summary": ("Profile Summary", "Summary", "Professional Summary", "About Me", "Objective"),
    "skills": ("Key Skills", "Technical Skills", "Skills", "Tech Stack", "Core Competencies"),
    "experience": ("Work Experience", "Professional Experience", "Experience", "Work History"),
    "projects": ("Projects", "Academic Projects", "Key Projects"),
    "education": ("Education", "Academic Background", "Academic Qualifications", "Qualifications"),
    "details": ("Personal Details", "Other Details", "Additional Information"),
    "other": ("Certifications & Learning", "Other", "Learning"),
}
SKILL_GROUPS: dict[str, tuple[SkillCategory, ...]] = {
    "Languages": (SkillCategory.LANGUAGE,),
    "Frameworks & Libraries": (
        SkillCategory.BACKEND,
        SkillCategory.FRONTEND,
        SkillCategory.MOBILE,
        SkillCategory.ML_AI,
    ),
    "Databases": (SkillCategory.DATABASE,),
    "Cloud & DevOps": (SkillCategory.CLOUD, SkillCategory.DEVOPS, SkillCategory.OS),
    "Data": (SkillCategory.DATA_ENGINEERING, SkillCategory.ANALYTICS),
    "Testing & Security": (SkillCategory.TESTING, SkillCategory.SECURITY),
    "Tools & Practices": (SkillCategory.TOOL, SkillCategory.PRACTICE),
}
# Bullet topics. They must not name any taxonomy skill, or the text would claim a skill the
# answer key doesn't list (a test runs the matcher over every topic).
WORK_OBJECTS: dict[RoleFamily, tuple[str, ...]] = {
    RoleFamily.BACKEND: (
        "payment processing services",
        "an order management system",
        "high-throughput backend services",
        "a notification platform",
    ),
    RoleFamily.FRONTEND: (
        "a customer-facing web dashboard",
        "a reusable component library",
        "the checkout flow",
        "an admin console",
    ),
    RoleFamily.FULLSTACK: (
        "an internal CRM",
        "a booking platform",
        "a seller portal",
        "end-to-end features for a B2B product",
    ),
    RoleFamily.MOBILE: (
        "a consumer mobile app",
        "offline sync for the field-sales app",
        "the in-app payments module",
        "app onboarding flows",
    ),
    RoleFamily.DATA_ENGINEER: (
        "batch and streaming ingestion jobs",
        "the finance reporting layer",
        "data quality checks",
        "change capture feeds from OLTP sources",
    ),
    RoleFamily.DATA_SCIENTIST: (
        "churn prediction models",
        "a demand prediction model",
        "credit risk scorecards",
        "customer segmentation",
    ),
    RoleFamily.DATA_ANALYST: (
        "weekly business reports",
        "funnel and cohort analyses",
        "sales performance reviews",
        "ad-hoc analyses for leadership",
    ),
    RoleFamily.ML_ENGINEER: (
        "a recommendation service",
        "a support chatbot",
        "model training and serving workflows",
        "a document classifier",
    ),
    RoleFamily.DEVOPS_SRE: (
        "release automation",
        "production cluster operations",
        "deployment rollback tooling",
        "environment provisioning",
    ),
    RoleFamily.CLOUD_PLATFORM: (
        "a multi-account landing zone",
        "cloud cost optimisation",
        "network and access setup",
        "migration of on-prem workloads",
    ),
    RoleFamily.QA_SDET: (
        "an automated test framework",
        "regression suites for releases",
        "end-to-end test coverage",
        "release quality gates",
    ),
    RoleFamily.SECURITY: (
        "secure design reviews",
        "vulnerability assessments",
        "threat detection use cases",
        "the access hardening programme",
    ),
    RoleFamily.PRODUCT_MANAGER: (
        "the product roadmap",
        "a new onboarding journey",
        "pricing experiments",
        "the B2B reporting product",
    ),
}
VERBS = (
    "Built",
    "Developed",
    "Designed",
    "Implemented",
    "Owned",
    "Led",
    "Worked on",
    "Delivered",
    "Maintained",
    "Automated",
    "Migrated",
    "Improved",
)
IMPACT = (
    "reducing latency by {n}%",
    "cutting costs by {n}%",
    "improving conversion by {n}%",
    "serving {n}K+ daily users",
    "reducing manual effort by {n}%",
    "with {n}% test coverage",
    "",
    "",
    "",
)
DEGREES: dict[EducationLevel, tuple[str, ...]] = {
    EducationLevel.DIPLOMA: ("Diploma",),
    EducationLevel.BACHELORS: ("B.Tech", "B.E.", "BCA", "B.Sc"),
    EducationLevel.MASTERS: ("M.Tech", "MCA", "M.Sc", "MBA", "M.S."),
    EducationLevel.PHD: ("Ph.D.",),
}
INSTITUTE_SUFFIX = (
    "Institute of Technology",
    "College of Engineering",
    "University",
    "Institute of Engineering & Technology",
)
INSTITUTE_HEADS = (
    "Sahyadri",
    "Vindhya",
    "Narmada",
    "Kaveri",
    "Aravali",
    "Godavari",
    "Nilgiri",
    "Satpura",
    "Shivalik",
    "Malabar",
    "Konkan",
    "Deccan",
)
DATE_FORMATS = ("%b %Y", "%m/%Y", "%B %Y", "%Y-%m", "%b'%y")
PRESENT = ("Present", "Till Date", "Current", "present")
LEARNING = (
    "Currently learning {s}.",
    "Exploring {s} through online courses.",
    "Basic exposure to {s} (academic).",
    "Planning to upskill in {s}.",
)


# ----------------------------------------------------------------------------- builder
@dataclass
class _Doc:
    """Appends text and records skill spans as it goes."""

    rng: np.random.Generator
    typo_rate: float
    parts: list[str] = field(default_factory=list)
    pos: int = 0
    mentions: list[SkillMention] = field(default_factory=list)

    def text(self, s: str, *, typos: bool = True) -> None:
        if typos and self.typo_rate:
            s = " ".join(self._typo(w) for w in s.split(" "))
        self.parts.append(s)
        self.pos += len(s)

    def skill(
        self,
        skill_id: str,
        surface: str,
        section: Section,
        *,
        claimed: bool = True,
        typo_rate: float = 0.0,
    ) -> None:
        typo = False
        if typo_rate and len(surface) >= 6 and surface.isalpha() and self.rng.random() < typo_rate:
            surface, typo = _swap(surface, self.rng), True
        start = self.pos
        self.parts.append(surface)
        self.pos += len(surface)
        self.mentions.append(
            SkillMention(
                skill_id=skill_id,
                start=start,
                end=self.pos,
                surface=surface,
                section=section,
                claimed=claimed,
                typo=typo,
            )
        )

    def _typo(self, word: str) -> str:
        if len(word) > 4 and word.isalpha() and self.rng.random() < self.typo_rate:
            return _swap(word, self.rng)
        return word

    def render(self) -> str:
        return "".join(self.parts)


def _swap(word: str, rng: np.random.Generator) -> str:
    """Swap two adjacent inner letters: the commonest typing slip."""
    i = int(rng.integers(1, len(word) - 2))
    return word[:i] + word[i + 1] + word[i] + word[i + 2 :]


# ----------------------------------------------------------------------------- generator
class ResumeGenerator:
    def __init__(
        self, taxonomy: Taxonomy, companies: Sequence[Company], seed: int, as_of: date
    ) -> None:
        self.taxonomy = taxonomy
        self.company_names = [c.name for c in companies] or ["Acme Software"]
        self.seed = seed
        self.as_of = as_of
        self._by_role_pool: dict[RoleFamily, list[str]] = {}

    def _rng(self, index: int) -> np.random.Generator:
        return np.random.default_rng([self.seed, STREAM_RESUME, index])

    def surface(self, skill: Skill, rng: np.random.Generator) -> str:
        """How a person might write this skill: display name, alias or a casing variant."""
        options = [skill.name, *skill.aliases, *skill.strict_aliases]
        name = (
            skill.name
            if rng.random() < 0.7 or len(options) == 1
            else options[int(rng.integers(len(options)))]
        )
        if name in skill.strict_aliases or (name == skill.name and skill.strict_aliases):
            return name  # ambiguous words ("Go", "R") only match with exact casing
        r = rng.random()
        if r < 0.12:
            return name.lower()
        if r < 0.18 and len(name) <= 5:
            return name.upper()
        return name

    def generate(
        self, index: int, cand: Candidate, pii: CandidatePII, learning_pool: Sequence[str]
    ) -> tuple[ResumeDocument, ResumeAnnotation]:
        rng = self._rng(index)
        years = cand.total_experience_years
        template: Template = (
            "fresher"
            if years < 1
            else ("naukri", "classic", "compact")[int(rng.choice(3, p=[0.5, 0.3, 0.2]))]
        )
        doc = _Doc(rng=rng, typo_rate=float(rng.choice([0.0, 0.004, 0.012], p=[0.5, 0.35, 0.15])))
        skill_typo = 0.03 if doc.typo_rate else 0.0
        skill_ids = [s.skill_id for s in cand.skills]

        # Which claimed skills go where: most in the skills section, some only in bullets.
        only_in_bullets = {s for s in skill_ids if rng.random() < 0.15}
        if len(only_in_bullets) == len(skill_ids):
            only_in_bullets.discard(skill_ids[0])
        listed = [s for s in skill_ids if s not in only_in_bullets]
        in_bullets = list(only_in_bullets) + [s for s in listed if rng.random() < 0.35]
        rng.shuffle(in_bullets)

        history = self._history(cand, rng)
        fmt = DATE_FORMATS[int(rng.integers(len(DATE_FORMATS)))]
        present = PRESENT[int(rng.integers(len(PRESENT)))]
        heading_style = int(rng.integers(3))

        def heading(sec: Section) -> None:
            options = HEADINGS[sec]
            h = options[int(rng.integers(len(options)))]
            # One heading style per resume: Title Case, UPPER CASE, or Title Case with a colon.
            h = (h.title(), h.upper(), f"{h.title()}:")[heading_style]
            sep = "" if not doc.pos else ("\n" if doc.parts[-1].endswith("\n") else "\n\n")
            doc.text(f"{sep}{h}\n", typos=False)

        # header
        doc.text(f"{pii.full_name}\n", typos=False)
        doc.text(f"{pii.email} | {cand.current_city.value.title()}\n", typos=False)
        if template != "compact":
            doc.text(f"{cand.headline}\n", typos=False)

        sections: list[Section] = ["summary", "skills", "experience", "education"]
        if template == "fresher":
            sections = ["summary", "education", "skills", "projects", "experience"]
        elif rng.random() < 0.4:
            sections[1], sections[2] = sections[2], sections[1]  # experience before skills
        if template == "naukri":
            sections.append("details")
        traps = [s for s in learning_pool if s not in skill_ids]
        if traps and rng.random() < 0.18:
            sections.append("other")

        stated_years: float | None = None
        for sec in sections:
            if sec == "summary":
                heading(sec)
                stated_years = self._summary(doc, cand, rng, template)
            elif sec == "skills":
                heading(sec)
                self._skills_section(doc, listed, template, rng, skill_typo)
            elif sec == "experience" and history:
                heading(sec)
                self._experience(
                    doc,
                    cand,
                    history,
                    in_bullets,
                    fmt,
                    present,
                    rng,
                    skill_typo,
                    section="experience",
                )
                in_bullets = []
            elif sec == "projects":
                heading(sec)
                self._projects(doc, cand, in_bullets, rng, skill_typo)
                in_bullets = []
            elif sec == "education":
                heading(sec)
                self._education(doc, cand, rng)
            elif sec == "details":
                heading(sec)
                stated_years = stated_years if stated_years is not None else years
                self._details(doc, cand, rng, stated_years)
            elif sec == "other":
                heading(sec)
                trap = traps[int(rng.integers(len(traps)))]
                line = LEARNING[int(rng.integers(len(LEARNING)))]
                before, after = line.split("{s}")
                doc.text(before)
                doc.skill(trap, self.surface(self.taxonomy.get(trap), rng), "other", claimed=False)
                doc.text(after)
        if in_bullets:  # no experience/projects section rendered them: append to skills
            doc.text("\n" if doc.pos else "")
            self._skills_section(doc, in_bullets, "compact", rng, skill_typo)

        text = doc.render()
        doc_id = f"res_{index:06d}"
        details = template == "naukri"
        annotation = ResumeAnnotation(
            doc_id=doc_id,
            candidate_id=cand.candidate_id,
            claimed_skill_ids=sorted(skill_ids),
            mentions=doc.mentions,
            stated_total_experience_years=stated_years
            if stated_years is not None
            else (years if details else None),
            stated_current_ctc_lpa=cand.current_ctc_lpa if details else None,
            stated_expected_ctc_lpa=cand.expected_ctc_lpa if details else None,
            stated_notice_period_days=int(cand.notice_period) if details else None,
            work_history=history,
        )
        return ResumeDocument(
            doc_id=doc_id, candidate_id=cand.candidate_id, template=template, text=text
        ), annotation

    # ------------------------------------------------------------------ sections
    def _summary(
        self, doc: _Doc, cand: Candidate, rng: np.random.Generator, template: Template
    ) -> float | None:
        years = cand.total_experience_years
        role = (
            cand.headline.lower()
            .replace("associate ", "")
            .replace("senior ", "")
            .replace("lead ", "")
        )
        if template == "fresher" or years < 1:
            doc.text(
                f"Motivated graduate seeking an entry-level {role} role where I can apply my "
                "skills and learn from experienced engineers."
            )
            return None
        if rng.random() < 0.25:
            doc.text(f"Results-driven {role} focused on clean, reliable delivery.")
            return None
        plus = "+" if rng.random() < 0.5 else ""
        shown = f"{years:g}{plus}"
        doc.text(
            f"{cand.headline} with {shown} years of experience building and shipping "
            "production systems. Comfortable owning features end to end."
        )
        return years

    def _skills_section(
        self,
        doc: _Doc,
        skill_ids: Sequence[str],
        template: Template,
        rng: np.random.Generator,
        typo_rate: float,
    ) -> None:
        if not skill_ids:
            doc.text("See experience.")
            return
        if template == "classic":
            groups: dict[str, list[str]] = {}
            for s in skill_ids:
                cat = self.taxonomy.get(s).category
                g = next((name for name, cats in SKILL_GROUPS.items() if cat in cats), "Other")
                groups.setdefault(g, []).append(s)
            for n, (g, ids) in enumerate(groups.items()):
                doc.text(f"{'' if n == 0 else chr(10)}{g}: ", typos=False)
                self._skill_list(doc, ids, ", ", rng, typo_rate)
            return
        sep = {"naukri": ", ", "compact": " | ", "fresher": ", "}[template]
        self._skill_list(doc, skill_ids, sep, rng, typo_rate)

    def _skill_list(
        self, doc: _Doc, ids: Sequence[str], sep: str, rng: np.random.Generator, typo_rate: float
    ) -> None:
        for n, s in enumerate(ids):
            if n:
                doc.text(sep, typos=False)
            doc.skill(s, self.surface(self.taxonomy.get(s), rng), "skills", typo_rate=typo_rate)

    def _bullet(
        self,
        doc: _Doc,
        role: RoleFamily,
        skills: Sequence[str],
        rng: np.random.Generator,
        typo_rate: float,
        section: Section,
        used: set[str] | None = None,
    ) -> None:
        verb = VERBS[int(rng.integers(len(VERBS)))]
        objs = [o for o in WORK_OBJECTS[role] if used is None or o not in used] or list(
            WORK_OBJECTS[role]
        )
        obj = objs[int(rng.integers(len(objs)))]
        if used is not None:
            used.add(obj)
        impact = IMPACT[int(rng.integers(len(IMPACT)))].format(n=int(rng.integers(10, 60)))
        doc.text(f"\n- {verb} {obj}")
        if skills:
            doc.text(" using ", typos=False)
            for n, s in enumerate(skills):
                if n:
                    doc.text(" and " if n == len(skills) - 1 else ", ", typos=False)
                doc.skill(s, self.surface(self.taxonomy.get(s), rng), section, typo_rate=typo_rate)
        doc.text(f", {impact}." if impact else ".")

    def _experience(
        self,
        doc: _Doc,
        cand: Candidate,
        history: Sequence[WorkEntry],
        bullet_skills: list[str],
        fmt: str,
        present: str,
        rng: np.random.Generator,
        typo_rate: float,
        section: Section,
    ) -> None:
        queue = list(bullet_skills)
        for n, job in enumerate(history):
            end = present if job.end is None else job.end.strftime(fmt)
            doc.text(
                f"{'' if n == 0 else chr(10) + chr(10)}{job.title} | {job.company} | "
                f"{job.start.strftime(fmt)} - {end}",
                typos=False,
            )
            n_bullets = int(rng.integers(2, 4)) if n == 0 else int(rng.integers(1, 3))
            # The current job carries most skills; leftovers spill into the last bullet.
            share = len(queue) if n == len(history) - 1 else math.ceil(len(queue) * 0.7)
            mine, queue = queue[:share], queue[share:]
            used: set[str] = set()  # no repeated bullet topic within a job
            for b in range(n_bullets):
                chunk = mine[b::n_bullets][:3]
                rest = mine[b::n_bullets][3:]
                self._bullet(doc, cand.role_family, chunk, rng, typo_rate, section, used)
                for k in range(0, len(rest), 3):
                    self._bullet(
                        doc, cand.role_family, rest[k : k + 3], rng, typo_rate, section, used
                    )

    def _projects(
        self,
        doc: _Doc,
        cand: Candidate,
        skills: list[str],
        rng: np.random.Generator,
        typo_rate: float,
    ) -> None:
        chunks = [skills[i : i + 3] for i in range(0, len(skills), 3)] or [[]]
        for n, chunk in enumerate(chunks):
            doc.text(f"{'' if n == 0 else chr(10)}Project {n + 1}:", typos=False)
            self._bullet(doc, cand.role_family, chunk, rng, typo_rate, "projects")

    def _education(self, doc: _Doc, cand: Candidate, rng: np.random.Generator) -> None:
        for n, edu in enumerate(cand.education):
            degrees = DEGREES[edu.level]
            degree = degrees[int(rng.integers(len(degrees)))]
            inst = (
                f"{INSTITUTE_HEADS[int(rng.integers(len(INSTITUTE_HEADS)))]} "
                f"{INSTITUTE_SUFFIX[int(rng.integers(len(INSTITUTE_SUFFIX)))]}"
            )
            year = f" ({edu.graduation_year})" if edu.graduation_year else ""
            doc.text(
                f"{'' if n == 0 else chr(10)}{degree} in {edu.field_of_study.title()}, "
                f"{inst}{year}",
                typos=False,
            )

    def _details(self, doc: _Doc, cand: Candidate, rng: np.random.Generator, years: float) -> None:
        y, m = int(years), round((years - int(years)) * 12)
        lines = [f"Total Experience: {y} Years {m} Months"]
        if cand.current_ctc_lpa is not None:
            lines.append(f"Current CTC: {cand.current_ctc_lpa:g} LPA")
        lines.append(f"Expected CTC: {cand.expected_ctc_lpa:g} LPA")
        notice = int(cand.notice_period)
        lines.append("Notice Period: " + ("Immediate" if notice == 0 else f"{notice} days"))
        prefs = ", ".join(c.value.title() for c in cand.preferred_cities)
        if prefs:
            lines.append(f"Preferred Location: {prefs}")
        doc.text("\n".join(lines), typos=False)

    # ------------------------------------------------------------------ history
    def _history(self, cand: Candidate, rng: np.random.Generator) -> list[WorkEntry]:
        months = round(cand.total_experience_years * 12)
        if months < 3:
            return []
        n_jobs = 1 if months < 18 else int(np.clip(1 + months / 34 + rng.normal(0, 0.7), 1, 5))
        n_jobs = min(n_jobs, max(1, months // 6))
        split = rng.dirichlet(np.ones(n_jobs) * 2.0)
        lengths = [max(6, round(x * months)) for x in split] if months >= 6 else [months]
        lengths[-1] += months - sum(lengths)  # exact total; may shrink the oldest job
        if lengths[-1] < 3:
            lengths = [months]
        current = cand.current_ctc_lpa is not None
        end = self.as_of if current else _add_months(self.as_of, -int(rng.integers(1, 4)))
        out: list[WorkEntry] = []
        elapsed = months
        for n, length in enumerate(lengths):  # newest first
            start = _add_months(end, -length)
            yrs_at_end = elapsed / 12
            seniority = Seniority.from_years(max(0.0, yrs_at_end - 0.01))
            title = (
                "Intern"
                if months < 12 and n == len(lengths) - 1 and not current
                else (title_for(cand.role_family, seniority))
            )
            out.append(
                WorkEntry(
                    company=self.company_names[int(rng.integers(len(self.company_names)))],
                    title=title,
                    start=start,
                    end=None if (n == 0 and current) else end,
                )
            )
            end = start
            elapsed -= length
        return out


def _add_months(d: date, months: int) -> date:
    y, m = divmod(d.month - 1 + months, 12)
    return date(d.year + y, m + 1, 1)


# ----------------------------------------------------------------------------- cli
def generate_resumes(out_dir: Path) -> tuple[list[ResumeDocument], list[ResumeAnnotation]]:
    world = load_world(out_dir)
    taxonomy = load_taxonomy()
    gen = ResumeGenerator(taxonomy, world.companies, world.config.seed, world.config.as_of.date())
    # Trap skills: common enough that a parser would plausibly mis-extract them.
    learning_pool = [
        s
        for s in (
            "python",
            "aws",
            "docker",
            "kubernetes",
            "react",
            "machine_learning",
            "llm",
            "go",
            "rust",
            "data_modeling",
            "system_design",
            "typescript",
        )
        if s in taxonomy
    ]
    docs, notes = [], []
    for i, (cand, pii) in enumerate(zip(world.candidates, world.candidate_pii, strict=True), 1):
        d, a = gen.generate(i, cand, pii, learning_pool)
        docs.append(d)
        notes.append(a)
    write_table(docs, out_dir / "documents" / "resumes.parquet")
    write_table(notes, out_dir / "oracle" / "resume_annotations.parquet")
    return docs, notes


def main() -> None:
    parser = argparse.ArgumentParser(description="Render synthetic resume text with gold labels")
    parser.add_argument("--scale", choices=sorted(SCALES), default="small")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dir", type=Path, default=None)
    args = parser.parse_args()
    out_dir = args.dir or default_dir(args.scale, args.seed)
    start = time.perf_counter()
    docs, _ = generate_resumes(out_dir)
    chars = sum(len(d.text) for d in docs)
    print(
        f"{len(docs):,} resumes ({chars / max(len(docs), 1):,.0f} chars on average) -> "
        f"{out_dir / 'documents'} in {time.perf_counter() - start:.1f}s"
    )


if __name__ == "__main__":
    main()
