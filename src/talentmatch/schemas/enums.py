"""Controlled vocabularies for the Indian tech job market.

Enums are ``StrEnum`` so they serialize as plain strings in JSON, Parquet and Postgres.
"""

from __future__ import annotations

from enum import IntEnum, StrEnum


class RoleFamily(StrEnum):
    BACKEND = "backend"
    FRONTEND = "frontend"
    FULLSTACK = "fullstack"
    MOBILE = "mobile"
    DATA_ENGINEER = "data_engineer"
    DATA_SCIENTIST = "data_scientist"
    DATA_ANALYST = "data_analyst"
    ML_ENGINEER = "ml_engineer"
    DEVOPS_SRE = "devops_sre"
    CLOUD_PLATFORM = "cloud_platform"
    QA_SDET = "qa_sdet"
    SECURITY = "security"
    PRODUCT_MANAGER = "product_manager"


class Seniority(StrEnum):
    INTERN = "intern"
    FRESHER = "fresher"  # 0-1 yrs
    JUNIOR = "junior"  # 1-3
    MID = "mid"  # 3-6
    SENIOR = "senior"  # 6-10
    LEAD = "lead"  # 10+

    @classmethod
    def from_years(cls, years: float) -> Seniority:
        """Map total experience to a seniority band. Interns are never inferred from years."""
        if years < 0:
            raise ValueError("years must be >= 0")
        if years < 1:
            return cls.FRESHER
        if years < 3:
            return cls.JUNIOR
        if years < 6:
            return cls.MID
        if years < 10:
            return cls.SENIOR
        return cls.LEAD

    @property
    def experience_band(self) -> tuple[float, float]:
        """Typical (min, max) years for the band. Upper bound of LEAD is open-ended (40)."""
        return _SENIORITY_BANDS[self]


_SENIORITY_BANDS: dict[Seniority, tuple[float, float]] = {
    Seniority.INTERN: (0.0, 1.0),
    Seniority.FRESHER: (0.0, 1.0),
    Seniority.JUNIOR: (1.0, 3.0),
    Seniority.MID: (3.0, 6.0),
    Seniority.SENIOR: (6.0, 10.0),
    Seniority.LEAD: (10.0, 40.0),
}


class City(StrEnum):
    BENGALURU = "bengaluru"
    HYDERABAD = "hyderabad"
    PUNE = "pune"
    GURUGRAM = "gurugram"
    NOIDA = "noida"
    DELHI = "delhi"
    CHENNAI = "chennai"
    MUMBAI = "mumbai"
    KOLKATA = "kolkata"
    AHMEDABAD = "ahmedabad"
    KOCHI = "kochi"
    JAIPUR = "jaipur"
    INDORE = "indore"
    CHANDIGARH = "chandigarh"
    COIMBATORE = "coimbatore"

    @property
    def metro(self) -> str:
        """Metro region; used for 'same metro' location match (e.g. Noida ~ Gurugram)."""
        return _METRO.get(self, self.value)


_METRO: dict[City, str] = {
    City.GURUGRAM: "ncr",
    City.NOIDA: "ncr",
    City.DELHI: "ncr",
}


class WorkMode(StrEnum):
    ONSITE = "onsite"
    HYBRID = "hybrid"
    REMOTE = "remote"


class NoticePeriod(IntEnum):
    """Notice period in days, as commonly stated on Indian job portals."""

    IMMEDIATE = 0
    DAYS_15 = 15
    DAYS_30 = 30
    DAYS_60 = 60
    DAYS_90 = 90


class CompanyType(StrEnum):
    PRODUCT = "product"
    SERVICE = "service"  # IT services / consulting
    STARTUP = "startup"
    GCC = "gcc"  # global capability centre of a foreign MNC
    MNC = "mnc"


class CompanySize(StrEnum):
    S_1_50 = "1-50"
    S_51_200 = "51-200"
    S_201_1000 = "201-1000"
    S_1001_5000 = "1001-5000"
    S_5001_PLUS = "5001+"


class Industry(StrEnum):
    SOFTWARE = "software"
    FINTECH = "fintech"
    ECOMMERCE = "ecommerce"
    EDTECH = "edtech"
    HEALTHTECH = "healthtech"
    SAAS = "saas"
    IT_SERVICES = "it_services"
    BFSI = "bfsi"  # banking, financial services and insurance
    TELECOM = "telecom"
    MEDIA = "media"
    LOGISTICS = "logistics"
    GAMING = "gaming"


class Proficiency(StrEnum):
    BEGINNER = "beginner"
    INTERMEDIATE = "intermediate"
    ADVANCED = "advanced"
    EXPERT = "expert"


class EducationLevel(StrEnum):
    DIPLOMA = "diploma"
    BACHELORS = "bachelors"  # B.Tech / B.E. / B.Sc / BCA
    MASTERS = "masters"  # M.Tech / M.S. / MCA / MBA
    PHD = "phd"


class JobStatus(StrEnum):
    DRAFT = "draft"
    OPEN = "open"
    PAUSED = "paused"
    CLOSED = "closed"


class ApplicationStatus(StrEnum):
    """Hiring funnel. Order matters: it defines graded relevance labels."""

    APPLIED = "applied"
    VIEWED = "viewed"
    SHORTLISTED = "shortlisted"
    INTERVIEW = "interview"
    OFFER = "offer"
    HIRED = "hired"
    REJECTED = "rejected"
    WITHDRAWN = "withdrawn"


class ActorType(StrEnum):
    CANDIDATE = "candidate"
    RECRUITER = "recruiter"
    SYSTEM = "system"


class TargetType(StrEnum):
    JOB = "job"
    CANDIDATE = "candidate"


class EventType(StrEnum):
    # candidate -> job
    IMPRESSION = "impression"
    CLICK = "click"
    SAVE = "save"
    APPLY = "apply"
    DISMISS = "dismiss"
    # recruiter -> candidate
    PROFILE_VIEW = "profile_view"
    SHORTLIST = "shortlist"
    REJECT = "reject"
    INTERVIEW = "interview"
    OFFER = "offer"
    HIRE = "hire"


class Surface(StrEnum):
    """Where a recommendation was shown; needed for position-bias and attribution."""

    CANDIDATE_FEED = "candidate_feed"
    JOB_SEARCH = "job_search"
    SIMILAR_JOBS = "similar_jobs"
    RECRUITER_SHORTLIST = "recruiter_shortlist"
    APPLICANT_LIST = "applicant_list"
    SIMILAR_CANDIDATES = "similar_candidates"
    ALERT = "alert"


class SkillCategory(StrEnum):
    LANGUAGE = "language"
    FRONTEND = "frontend"
    BACKEND = "backend"
    MOBILE = "mobile"
    DATABASE = "database"
    DATA_ENGINEERING = "data_engineering"
    ML_AI = "ml_ai"
    ANALYTICS = "analytics"
    CLOUD = "cloud"
    DEVOPS = "devops"
    TESTING = "testing"
    SECURITY = "security"
    OS = "os"
    TOOL = "tool"
    PRACTICE = "practice"  # methodologies & CS fundamentals: agile, DSA, system design
