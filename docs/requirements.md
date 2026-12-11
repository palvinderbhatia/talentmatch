# TalentMatch — Requirements Specification (v1.0)

> Two-sided job ↔ candidate recommendation system for the Indian tech job market.
> **Built to production standards, run at laptop scale.** Each component records
> what it would be at production scale and why it was chosen.

| | |
|---|---|
| Status | v1.0 (baseline) |
| Last updated | 2026-12-10 |
| Focus | Recommendation and machine-learning system. A thin demo UI only |
| Constraint | Free and open-source tools only. Runs on a laptop (Apple M3, 16 GB RAM) |

---

## 1. Goals and scope

### 1.1 Goals
1. Recommend **relevant jobs to candidates** and **relevant candidates to recruiters**.
2. Optimize for **two-sided (reciprocal) fit**: the candidate wants the job *and* the recruiter wants the candidate.
3. Show a production-grade ML lifecycle: data contracts, a feature store, training, evaluation, a model registry, serving, monitoring and retraining.
4. Every recommendation can be **explained** and **audited for fairness**.

### 1.2 In scope
- Parsing resumes and job descriptions (JDs) into structured profiles.
- Normalizing skills to a canonical tech-skill taxonomy.
- Retrieval, ranking, re-ranking and explanation services behind REST APIs.
- Logging interaction events and feeding them back into training.
- Offline evaluation, A/B-testing infrastructure, monitoring.
- A minimal Streamlit demo of the candidate and recruiter flows.

### 1.3 Out of scope (v1)
- Full product features: authentication UI, messaging, payments, notifications and email alerts, company admin portal.
- Non-tech job categories and markets outside India.
- Real personal data. All data is public or synthetic.

### 1.4 Domain assumptions (India, tech jobs)
| Attribute | Values |
|---|---|
| Roles | SDE / Backend / Frontend / Full-stack, Data Engineer, Data Scientist, ML Engineer, DevOps / SRE, QA / SDET, Mobile, Cloud / Platform, Security, Product / Tech PM |
| Seniority | Intern, Fresher (0–1 yr), Junior (1–3), Mid (3–6), Senior (6–10), Lead / Staff (10+) |
| Locations | Bengaluru, Hyderabad, Pune, Delhi NCR (Gurugram / Noida), Chennai, Mumbai, Kolkata, Ahmedabad, Remote, Hybrid |
| Salary | CTC (cost to company) in LPA (lakhs per year), as a range for jobs and current / expected for candidates |
| Notice period | Immediate, 15, 30, 60, 90 days |
| Work authorization | Assumed Indian work rights. Field kept for future use |

---

## 2. Actors and entities

| Actor | Description | Primary needs |
|---|---|---|
| **Candidate** | Job seeker with a profile and a resume | A relevant, fresh job feed with reasons for each match |
| **Recruiter** | Hires for one or more jobs of a company | A ranked shortlist of good candidates who are likely to respond |
| **Company** | Employer that owns jobs and recruiters | Hiring quality. Its attributes (size, industry, location) feed matching |
| **Admin / ML ops** (internal) | Runs the platform | Monitoring, model promotion, fairness reports |

### 2.1 Core entities

```mermaid
erDiagram
    COMPANY ||--o{ RECRUITER : employs
    COMPANY ||--o{ JOB : posts
    RECRUITER ||--o{ JOB : owns
    CANDIDATE ||--o{ RESUME : uploads
    CANDIDATE ||--o{ APPLICATION : submits
    JOB ||--o{ APPLICATION : receives
    CANDIDATE ||--o{ INTERACTION : generates
    RECRUITER ||--o{ INTERACTION : generates
    JOB }o--o{ SKILL : requires
    CANDIDATE }o--o{ SKILL : has
    SKILL }o--o{ SKILL : related_to
```

| Entity | Key fields |
|---|---|
| Candidate | id, current title, total experience (yrs), skills [skill_id, years, proficiency], location, preferred locations, open to remote, current / expected CTC, notice period, education, last active |
| Resume | id, candidate_id, raw text, parsed JSON, parser version, parse confidence |
| Company | id, name, industry, size band, HQ city, type (product / service / startup / MNC) |
| Job | id, company_id, recruiter_id, title, role family, seniority, required skills, nice-to-have skills, experience min / max, CTC min / max, locations, work mode, posted_at, expires_at, status |
| Application | candidate_id, job_id, applied_at, status (applied → viewed → shortlisted → interview → offer → hired / rejected) |
| Interaction | event_id, actor_type, actor_id, target_type, target_id, event_type, context (surface, rank position, model version, experiment arm), ts |
| Skill | id, canonical name, aliases, category, parent / related skills |

---

## 3. Functional requirements

Priority: **P0** = MVP, **P1** = should have, **P2** = stretch.

### 3.1 Ingestion and parsing
| ID | Requirement | Pri |
|---|---|---|
| FR-P1 | Accept resumes (PDF / DOCX / TXT) and JDs (text) and extract their raw text | P0 |
| FR-P2 | Parse into structured JSON matching a versioned schema (Pydantic) | P0 |
| FR-P3 | **Two-tier parsing.** An LLM (Ollama) parser produces a gold set; a fast rules / NER parser handles bulk and real-time traffic | P0 |
| FR-P4 | Normalize skills to canonical taxonomy ids (alias matching, fuzzy matching, embedding nearest-neighbour fallback) | P0 |
| FR-P5 | Store parser version and confidence. Send low-confidence parses to the LLM parser | P1 |
| FR-P6 | Parsing is asynchronous: an upload event is queued, processed, then the profile-updated event is emitted | P1 |

### 3.2 Candidate-facing recommendations
| ID | Requirement | Pri |
|---|---|---|
| FR-C1 | `GET /candidates/{id}/recommendations`: ranked job feed, paginated | P0 |
| FR-C2 | `GET /jobs/{id}/similar`: similar jobs | P0 |
| FR-C3 | Search (query plus filters on location, experience, CTC, work mode) with results personalized to the candidate | P1 |
| FR-C4 | Log feedback events: impression, click, save, apply, dismiss | P0 |
| FR-C5 | A match explanation per job (matched skills, missing skills, experience / salary / location fit) | P0 |
| FR-C6 | Skill-gap insights ("adding X makes you eligible for N% more jobs") | P2 |

### 3.3 Recruiter-facing recommendations
| ID | Requirement | Pri |
|---|---|---|
| FR-R1 | `GET /jobs/{id}/candidates`: ranked shortlist of candidates who have not applied | P0 |
| FR-R2 | `GET /jobs/{id}/applicants`: applicants ranked by fit | P0 |
| FR-R3 | `GET /candidates/{id}/similar`: "more like this candidate" | P1 |
| FR-R4 | Pipeline actions (shortlist, reject, interview, hire) logged as training labels | P0 |
| FR-R5 | Match score (0–100) plus an explanation per candidate | P0 |

### 3.4 Recommendation engine
| ID | Requirement | Pri |
|---|---|---|
| FR-E1 | **Hard filters** before ranking: job open or not expired, experience within tolerance, location / remote compatible, CTC ranges overlap, notice period acceptable | P0 |
| FR-E2 | **Hybrid retrieval**: dense ANN (embeddings) plus BM25 keyword search plus skill-overlap candidates, merged with Reciprocal Rank Fusion (RRF), giving about 500 candidates | P0 |
| FR-E3 | **Learning-to-rank** (LightGBM LambdaRank) over match, behavioural and context features | P0 |
| FR-E4 | **Reciprocal score**: P(candidate applies) × P(recruiter shortlists), combined with a tunable weight | P1 |
| FR-E5 | **Re-ranking**: freshness boost, diversity across companies and roles (MMR), and a capacity penalty so over-applied jobs are not flooded | P1 |
| FR-E6 | **Cold start**: content-only ranking for new candidates and jobs. A fallback chain (LTR → content → popularity) when a component fails | P0 |
| FR-E7 | **Explanations**: structured reasons built from features (deterministic). The LLM optionally rewrites them into natural language, cached | P0 |
| FR-E8 | Two-tower retrieval model trained on interactions | P2 |
| FR-E9 | Every response carries `request_id`, `model_version`, `experiment_arm` for attribution | P0 |

### 3.5 Data and ML lifecycle
| ID | Requirement | Pri |
|---|---|---|
| FR-M1 | Data generator for synthetic candidates, jobs and interactions with **known ground-truth fit**, configurable by scale and seed | P0 |
| FR-M2 | Data contracts (Pandera) validated at every pipeline boundary | P0 |
| FR-M3 | Feature store (Feast): one feature definition used by both training (offline) and serving (online) | P1 |
| FR-M4 | Point-in-time-correct training datasets (no label leakage) | P0 |
| FR-M5 | Training pipeline tracked in MLflow; models registered and promoted Staging → Production | P0 |
| FR-M6 | Offline evaluation compared against baselines (random, popularity, BM25, embeddings only) | P0 |
| FR-M7 | A/B framework: deterministic hashing of users into arms, logged exposure, analysis notebook | P1 |
| FR-M8 | Scheduled Airflow DAGs: ingest → features → train → evaluate → register | P1 |
| FR-M9 | Fairness report per model version | P1 |

### 3.6 Demo UI
| ID | Requirement | Pri |
|---|---|---|
| FR-U1 | Streamlit app: pick or upload a candidate and see the job feed with explanations | P0 |
| FR-U2 | Pick or create a job and see the ranked candidate shortlist with explanations | P0 |
| FR-U3 | Model and metrics page (current version, offline metrics, A/B arms) | P2 |

---

## 4. Non-functional requirements

### 4.1 Capacity estimation (production design point)

| Metric | Assumption | Estimate |
|---|---|---|
| Candidates | — | 10M total, about 2M daily active |
| Active jobs | 50K new per day, 30-day life | about 1M to 1.5M |
| Feed requests | 2M daily users × 5 per day | about 115 QPS average, **about 1.2K QPS peak** (10×) |
| Recruiter shortlist requests | 100K recruiters × 20 per day | about 25 QPS average, about 250 QPS peak |
| Events | 2M daily users × 50 events × about 200 B | **about 100M events per day, about 20 GB per day** |
| Candidate embeddings | 10M × 384 dimensions × 4 B | about 15 GB float32, **about 4 GB int8** |
| Job embeddings | 1.5M × 384 × 4 B | about 2.3 GB |
| Resume parsing | 200K uploads or updates per day | about 2.3 per second average. Async queue |

### 4.2 Laptop design point

| Metric | Value |
|---|---|
| Candidates / jobs / companies | 100K / 20K / 2K |
| Simulated interactions | about 5M |
| Gold-parsed (LLM) resumes and JDs | about 3K |
| Load test target | 100 QPS sustained on the feed endpoint |

### 4.3 Performance
| ID | Requirement |
|---|---|
| NFR-P1 | Feed and shortlist APIs: **p95 < 150 ms, p99 < 300 ms** (excluding LLM explanation) |
| NFR-P2 | Latency budget: filters + retrieval about 30 ms, feature fetch about 20 ms, LTR on 500 items about 30 ms, re-rank about 10 ms, headroom about 60 ms |
| NFR-P3 | Fast-parser throughput ≥ 50 documents per second per core. LLM parse is async (about 3–5 s each, local) |
| NFR-P4 | LLM explanations are async or cached and never block the ranking response |

### 4.4 Freshness
| ID | Requirement |
|---|---|
| NFR-F1 | A new job can be retrieved **within 5 minutes** of posting (streaming index update) |
| NFR-F2 | Profile edits show up in recommendations within 1 minute |
| NFR-F3 | Behavioural features (for example a job's application count) are at most 15 minutes stale |
| NFR-F4 | Ranking model retrained weekly (daily if the data supports it), with automated promotion gates |

### 4.5 Availability and resilience
| ID | Requirement |
|---|---|
| NFR-A1 | Serving availability 99.9% (production design target) |
| NFR-A2 | Graceful degradation: LTR fails → content score; vector store fails → BM25 / popularity; feature store fails → default features |
| NFR-A3 | Timeouts and circuit breakers on every downstream call |
| NFR-A4 | Event logging is fire-and-forget and never blocks serving |

### 4.6 ML quality
| ID | Requirement |
|---|---|
| NFR-Q1 | Offline metrics: **NDCG@10, Recall@50, MRR, coverage, diversity**. Candidate→job and job→candidate tracked separately |
| NFR-Q2 | A new model must beat production by at least 1% NDCG@10 with no fairness regression to be promoted |
| NFR-Q3 | Fast parser compared against the LLM gold set: skill F1 ≥ 0.85, experience-years MAE ≤ 1 yr |
| NFR-Q4 | Online metrics (simulated A/B): click-through rate (CTR), apply rate, recruiter shortlist rate, two-sided match rate |

### 4.7 Fairness, privacy, compliance
| ID | Requirement |
|---|---|
| NFR-S1 | **Protected attributes are never model features**: gender, age, religion, caste, marital status, photo, name |
| NFR-S2 | Proxy-leakage checks (for example college → caste or region proxies). Fairness report: exposure parity and selection-rate ratio across synthetic protected groups |
| NFR-S3 | Personal data (name, email, phone) stored separately from features and encrypted at rest. Contact details revealed only after the candidate applies or consents |
| NFR-S4 | Right to deletion: deleting a candidate purges profile, embeddings, cached features and the online index within 24 h. Training sets use pseudonymous ids |
| NFR-S5 | DPDP Act 2023 (India) principles: purpose limitation, consent and data minimization documented |

### 4.8 Security
| ID | Requirement |
|---|---|
| NFR-SEC1 | API authentication (JWT) with role scopes (candidate, recruiter, admin). A recruiter only sees their own company's jobs |
| NFR-SEC2 | Rate limiting and anti-scraping limits on candidate-search endpoints |
| NFR-SEC3 | Secrets in environment variables or `.env`, never committed. Dependency scanning in CI |

### 4.9 Observability
| ID | Requirement |
|---|---|
| NFR-O1 | RED metrics (rate, errors, duration) per endpoint in Prometheus with Grafana dashboards |
| NFR-O2 | Model metrics: score distribution, feature drift (Evidently), null / default feature rate, fallback rate |
| NFR-O3 | Structured JSON logs with `request_id` correlation |
| NFR-O4 | Alerting rules for latency SLO breach, drift threshold and pipeline failure |

### 4.10 Maintainability and reproducibility
| ID | Requirement |
|---|---|
| NFR-M1 | Monorepo of modular services. Typed (mypy), linted (ruff), tested (pytest, ≥ 80% coverage on core logic) |
| NFR-M2 | Reproducible: pinned dependencies (`uv.lock`), seeded data generation, versioned datasets and models |
| NFR-M3 | One command to bring up each Docker Compose profile. CI on GitHub Actions |
| NFR-M4 | Architecture decision records (ADRs) in `docs/adr/` for every major choice |

---

## 5. Architecture

### 5.1 System overview

```mermaid
flowchart LR
    subgraph Clients
        UI[Streamlit demo]
        API_C[REST clients]
    end

    subgraph Serving
        GW[FastAPI gateway<br/>auth · rate limit]
        REC[Recommendation service]
        RET[Retrieval<br/>ANN + BM25 + filters]
        RANK[Ranker<br/>LightGBM LambdaRank]
        RR[Re-ranker<br/>freshness · MMR · capacity]
        EXP[Explainer<br/>rules + LLM]
    end

    subgraph Data
        PG[(Postgres + pgvector)]
        RD[(Redis<br/>online features · cache)]
        RP{{Redpanda<br/>event stream}}
        LAKE[(Parquet / DuckDB<br/>offline store)]
    end

    subgraph Offline_ML["Offline / ML"]
        PARSE[Parser workers<br/>fast parser + LLM]
        FEAST[Feast feature store]
        AF[Airflow DAGs]
        TRAIN[Training + eval]
        MLF[MLflow registry]
        OLL[Ollama LLM]
    end

    subgraph Observability
        PROM[Prometheus] --> GRAF[Grafana]
        EVI[Evidently drift]
    end

    UI --> GW
    API_C --> GW
    GW --> REC
    REC --> RET --> PG
    REC --> RANK --> RD
    REC --> RR
    REC --> EXP --> OLL
    GW -- events --> RP
    RP --> LAKE
    RP --> PARSE --> PG
    PARSE --> OLL
    AF --> FEAST --> RD
    FEAST --> LAKE
    AF --> TRAIN --> MLF
    MLF -- model artifact --> RANK
    REC -. metrics .-> PROM
    LAKE --> EVI
```

### 5.2 Online request flow (candidate feed)

```mermaid
sequenceDiagram
    participant C as Client
    participant R as Rec service
    participant Re as Retrieval
    participant F as Feature store (Redis)
    participant M as Ranker
    participant X as Re-ranker
    participant K as Redpanda

    C->>R: GET /candidates/42/recommendations
    R->>Re: candidate profile + embedding
    Re-->>R: ~500 jobs (ANN ∪ BM25 ∪ skill-overlap, filtered)
    R->>F: batch get features (candidate, 500 jobs)
    F-->>R: feature vectors
    R->>M: score 500
    M-->>R: scores
    R->>X: diversity / freshness / capacity
    X-->>R: top 20 + reason codes
    R-->>C: results + request_id + model_version
    R--)K: impression events (async)
```

### 5.3 Ranking features (initial)

| Group | Examples |
|---|---|
| Content match | required-skill coverage, nice-to-have coverage, weighted skill Jaccard, embedding cosine (resume ↔ JD), title similarity, BM25 score |
| Constraint fit | experience gap (yrs below min / above max), CTC overlap ratio, location match (exact / same metro / remote), notice-period fit, seniority-level gap |
| Job context | job age (hours), number of applicants, company type / size, recruiter response rate |
| Candidate context | profile completeness, activity recency, historical apply rate |
| Behavioural | candidate × role-family CTR, job CTR / apply rate (smoothed), collaborative-filtering similarity |

### 5.4 Labels (graded relevance)
`hired = 4 > interview = 3 > shortlisted = 2 > applied = 1 > clicked = 0.5 > impression-only = 0`. A dismiss is an explicit negative.
Candidate→job and job→candidate get separate label definitions. They are combined for reciprocal scoring.

---

## 6. Technology stack (free and open source)

| Layer | Laptop choice | At production scale | Rationale |
|---|---|---|---|
| Language and packaging | Python 3.12, `uv` | same | Fast, reproducible |
| API | FastAPI, Pydantic v2, Uvicorn | same, behind an API gateway | Typed contracts, async |
| Main database | PostgreSQL 16 | Postgres with replicas or sharding | Relational source of truth |
| Vector search | pgvector (HNSW) | Qdrant / Milvus | Fewer moving parts locally |
| Keyword search | Postgres full-text search | OpenSearch | OpenSearch needs about 2 GB of RAM |
| Online features / cache | Redis (Valkey) | Redis Cluster | Sub-millisecond lookups |
| Event streaming | Redpanda | Kafka | Kafka-compatible API, lightweight |
| Feature store | Feast (offline Parquet, online Redis) | Feast / Tecton + BigQuery | Consistent training and serving features |
| Offline compute | DuckDB + Parquet (Polars) | Spark / BigQuery | Single-node speed |
| Orchestration | Airflow | Airflow (Cloud Composer) | Industry standard |
| Embeddings | sentence-transformers `BAAI/bge-small-en-v1.5` (MPS) | Fine-tuned model on GPU | Free, 384 dimensions |
| LLM | Ollama `qwen2.5:7b-instruct` behind an `LLMClient` interface | Hosted LLM / vLLM | Free, local, reliable JSON output |
| Ranking | LightGBM LambdaRank | same, plus a deep ranker | Strong learning-to-rank baseline |
| Experiment tracking / registry | MLflow | same | Versioning and promotion |
| Data validation | Pandera | Great Expectations | Data contracts |
| Monitoring | Prometheus, Grafana, Evidently | same | Service and model health |
| Testing / CI | pytest, Locust, GitHub Actions (free tier) | same | |
| UI | Streamlit | React | Demo only |
| Deploy | Docker Compose with profiles, optional `kind` | Kubernetes | Fits in 16 GB RAM |

### 6.1 Laptop resource plan (16 GB RAM)

| Profile | Services | Approx. RAM |
|---|---|---|
| `core` | Postgres, Redis, API, Streamlit | about 2.5 GB |
| `stream` | Redpanda, consumers | about 1.5 GB |
| `pipeline` | Airflow (standalone), MLflow | about 3 GB |
| `monitoring` | Prometheus, Grafana | about 0.7 GB |
| `llm` | Ollama (native macOS, not Docker, so it can use Apple's GPU) with a 7B Q4 model | about 5–6 GB |

Do not run all profiles at once. LLM gold-labelling runs as a separate batch job.

---

## 7. Key design decisions

| # | Decision | Alternatives | Why |
|---|---|---|---|
| D1 | Two-tier parsing: the LLM labels about 3K documents, a fast parser serves | LLM for everything | A local LLM at 3–5 s per document would take about 4 days for 100K. The pattern mirrors production cost control |
| D2 | Retrieve → rank → re-rank cascade | Score every pair | 100K × 20K = 2 billion pairs. A cascade keeps p95 under 150 ms |
| D3 | Hybrid retrieval (dense + BM25 + skills) with RRF | Dense only | Dense search misses exact skill or tool names; BM25 misses synonyms |
| D4 | LightGBM LambdaRank first, two-tower later | Deep model first | Strong on tabular features, interpretable, trains on a CPU |
| D5 | Synthetic interactions from a known ground-truth utility model | Public interaction data only | No public India-tech dataset of applications and recruiter actions exists. Known ground truth makes evaluation measurable |
| D6 | Deterministic, feature-based explanations; LLM for wording only | Free-form LLM reasons | Explanations stay faithful to the model and can be audited |
| D7 | pgvector instead of a dedicated vector database | Qdrant / Milvus | One less service at 100K scale. Swap path documented |

---

## 8. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Synthetic data too clean, so metrics are optimistic | Inject noise, position bias, popularity skew and irrational clicks. Report against baselines |
| Position bias in logged clicks | Log the rank position, use inverse propensity weighting (IPW), randomize a small exploration slice |
| Popular jobs flooded with applications | Capacity-aware re-ranking penalty |
| Feedback loops and filter bubbles | Exploration slot (ε-greedy), diversity constraint |
| Feature skew between training and serving | One Feast definition, point-in-time joins, a skew check in CI |
| Local LLM produces invalid JSON | Constrained JSON output, Pydantic validation, retry, fall back to the fast parser |

---

## 9. Proposed repository layout

```
talentmatch/
├── docs/            requirements.md, adr/, architecture diagrams
├── data/            raw/, interim/, processed/ (git-ignored), taxonomy/
├── src/talentmatch/
│   ├── schemas/     Pydantic domain models and data contracts
│   ├── taxonomy/    skill taxonomy and normalizer
│   ├── parsing/     fast parser, LLM parser, evaluation
│   ├── datagen/     synthetic candidates, jobs and interactions
│   ├── features/    feature definitions (Feast repo)
│   ├── retrieval/   embeddings, ANN, BM25, fusion
│   ├── ranking/     LTR training and inference
│   ├── reranking/   MMR, freshness, capacity
│   ├── explain/     reason codes and LLM rewrite
│   ├── serving/     FastAPI app
│   ├── events/      producers and consumers (Redpanda)
│   └── eval/        offline metrics, fairness, A/B analysis
├── pipelines/       Airflow DAGs
├── ui/              Streamlit app
├── infra/           docker-compose.yml (profiles), Grafana, Prometheus
├── tests/
└── notebooks/       EDA and analysis
```

---

## 10. Roadmap

| Phase | Deliverable |
|---|---|
| 0 | Requirements (this document) ✅ |
| 1 | Data sourcing: evaluate open datasets and taxonomies, decide the real vs synthetic split |
| 2 | Schemas, skill taxonomy, synthetic data generator, behaviour simulator ✅ |
| 3 | Parsing (fast + LLM) and parser evaluation |
| 4 | Baselines and retrieval (BM25, embeddings, hybrid) with offline evaluation |
| 5 | Feature store and LightGBM ranker, MLflow |
| 6 | Serving API, re-ranking, explanations, demo UI |
| 7 | Streaming events, Airflow DAGs, retraining loop |
| 8 | Monitoring, drift, fairness reports, load testing, A/B simulation |

---

## 11. Decision log

| Date | Decision |
|---|---|
| 2026-12-10 | Focus on the recommendation and ML system, built to production standards at laptop scale |
| 2026-12-10 | MVP = backend + recommendation engine + Streamlit demo |
| 2026-12-10 | Hybrid LLM use: parsing and explanations only |
| 2026-12-10 | Domain: India, tech jobs |
| 2026-12-10 | Free and open-source stack only. Local LLM through Ollama |
| 2026-12-10 | Data strategy approved (see [data-sources.md](data-sources.md)). ESCO deferred |
| 2026-12-11 | Synthetic generator: survey-fitted priors + explicit assumptions, latent ground truth, per-entity seeds ([ADR 0002](adr/0002-synthetic-data-generator.md)) |
| 2026-12-11 | Behaviour simulator: hash-bucketed policy arms (80% heuristic, 10% random, 10% popularity), 1/rank position bias, time-ordered recruiter funnel with capacity ([ADR 0003](adr/0003-behaviour-simulator.md)) |
| 2026-12-11 | Synthetic resume text rendered from observed profiles, with exact skill spans and "learning X" traps as parser gold labels ([ADR 0004](adr/0004-synthetic-resume-text.md)) |
