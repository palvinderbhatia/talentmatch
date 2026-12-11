# TalentMatch — Data Sources (Phase 1)

> Goal: decide what we take from public data and what we generate synthetically.
> Status: **approved** (2026-12-10). ESCO deferred: the MVP uses O*NET plus hand-curated aliases.

## 1. What the system needs

| # | Need | Used for |
|---|---|---|
| N1 | Skill taxonomy with aliases and relations | Skill normalization, skill-overlap features |
| N2 | Realistic **job descriptions** (India, tech) | Parsing, retrieval, ranking |
| N3 | Realistic **resumes** (tech) | Parsing, retrieval, ranking |
| N4 | Realistic **distributions**: role × experience × skills × salary × city | Making the synthetic data believable |
| N5 | **Interaction labels**: view, apply, shortlist, hire | Training and evaluating the ranker |
| N6 | Labeled resume ↔ JD fit pairs | External check of content matching |

## 2. Candidate sources

| Source | Covers | Size | Region | License / access | Verdict |
|---|---|---|---|---|---|
| [O*NET Technology Skills](https://www.onetcenter.org/dictionary/28.0/text/technology_skills.html) | N1 | Thousands of tools and technologies mapped to occupations | US | **CC BY 4.0** ([license](https://www.onetcenter.org/license_db.html)); cite the version | ✅ **Primary taxonomy seed** |
| [ESCO](https://esco.ec.europa.eu/en/use-esco/download) | N1 | About 13.9K skills with alternative labels and skill ↔ occupation relations | EU | Free download after email registration | ⏸️ **Deferred**: add later for broader aliases and relations |
| [Stack Overflow Developer Survey](https://survey.stackoverflow.co/) | N4 | About 50–90K respondents per year, including several thousand from India | Global (filter to India) | **ODbL 1.0** | ✅ **Key source for distributions**: role, years of experience, tech stack co-usage, compensation |
| [Naukri data-science jobs (Kaggle, anandhuh)](https://baselight.app/u/kaggle/dataset/anandhuh_data_science_jobs_in_india) | N2 | About 12K listings, May 2022, 5 columns | **India** | Kaggle; check the license on the page | ⚠️ Use for India title, city and experience patterns. Too thin for full JD text |
| [LinkedIn Job Postings 2023–24 (Kaggle, arshkon)](https://baselight.app/u/kaggle/dataset/arshkon_linkedin_job_postings) | N2 | About 124K postings, 31 columns, full descriptions | Mostly US | Kaggle; check the license | ✅ Filter to tech roles. Use for **JD text realism** and parser evaluation |
| [Resume Dataset (Kaggle, snehaanbhawal / LiveCareer)](https://baselight.app/u/kaggle/dataset/snehaanbhawal_resume_dataset) | N3 | About 2.4K resumes (text + PDF), 24 categories | US | Kaggle; scraped, license unclear | ⚠️ **Parser test set only** (the IT category). Not redistributed |
| [resume-job-description-fit (HF)](https://huggingface.co/datasets/cnamuangtoun/resume-job-description-fit) | N6 | Resume–JD pairs labeled Good / Potential / No Fit | Mixed | Hugging Face; check the dataset card | ✅ **External evaluation** of the embedding and content-match model |
| [resume-ats-score-v1-en (HF)](https://huggingface.co/datasets/0xnbk/resume-ats-score-v1-en) | N6 | About 6.4K resume–JD pairs with a numeric score | Mixed | Check the dataset card | Optional second evaluation set |
| [XING RecSys Challenge 2016/17](https://github.com/recsyschallenge/2016/blob/master/TrainingDataset.md) | N5 | 8.8M–322M interactions | DE | Challenge-only, anonymized, not openly distributed | ❌ Not usable. **Design reference only** (event types, impression logging) |
| Naukri scraping (e.g. Apify actors) | N2 | Live | India | Paid, and against the site's terms of service | ❌ Excluded: not free, and a legal risk |

**Gap:** no public, free source provides **interaction labels (N5)** for the Indian tech job market. The only real interaction datasets (XING) are anonymized and restricted. **So interactions must be simulated.** This was expected (design decision D5).

## 3. Recommended strategy: real distributions, synthetic entities, simulated behaviour

```mermaid
flowchart LR
    ONET[O*NET Tech Skills] --> TAX[Curated tech taxonomy<br/>~1.5K skills + aliases]
    ESCO[ESCO aliases/relations<br/>deferred] -.-> TAX
    MAN[Hand-curated India aliases<br/>k8s, ReactJS, GCP...] --> TAX

    SO[Stack Overflow survey<br/>India subset] --> DIST[Fitted distributions<br/>role·exp·stack·CTC]
    NK[Naukri DS jobs] --> DIST

    TAX --> GEN[Synthetic generator<br/>seeded, latent ground truth]
    DIST --> GEN
    GEN --> CAND[100K candidates]
    GEN --> JOBS[20K jobs / 2K companies]

    CAND & JOBS --> TXT[Text rendering<br/>templates + LLM paraphrase on subset]
    LI[LinkedIn JD text] -. style reference .-> TXT

    CAND & JOBS --> SIM[Behaviour simulator<br/>impressions · position bias · apply · recruiter actions]
    SIM --> INT[~5M interactions<br/>+ ground-truth utilities]

    KR[Kaggle resumes] --> PEVAL[Parser eval set]
    LI --> PEVAL
    HF[HF fit pairs] --> CEVAL[Content-match external eval]
```

### 3.1 Synthetic generator: the latent ground-truth model
Each entity has **hidden** true attributes. The observed profile and text are a noisy rendering of them:
- **Candidate:** true skill vector (skill → proficiency), true years of experience, role family, preferences (cities, remote, minimum CTC, company type), activity level, responsiveness.
- **Job:** required and nice-to-have skills, experience band, CTC band, city and work mode, company attractiveness, recruiter selectivity.
- **Ground-truth utilities:**
  - `U_cand(c, j)`: skill fit + CTC uplift + location preference + company attractiveness + noise.
  - `U_rec(j, c)`: required-skill coverage + experience fit + notice period + selectivity + noise.

### 3.2 Behaviour simulator
1. A logging policy (initially random or popularity-based, later the model itself) shows a ranked list of K jobs.
2. **Position bias**: P(examine | rank) ∝ 1 / rank^η.
3. P(click | examined) = σ(U_cand). P(apply | click) = σ(U_cand − apply cost).
4. The recruiter reviews applicants: P(shortlist) = σ(U_rec). Then interview, offer and hire follow a funnel with job **capacity**.
5. Add realism: popularity skew, inactive users, irrational clicks, job expiry and time drift.

This lets us measure ranking quality against the **true** utilities (an oracle NDCG), not only the logged labels. It also lets us demonstrate position-bias correction (IPW) and an offline-to-online gap.

### 3.3 Text rendering
- All 100K / 20K entities get template-based resume and JD text, with varied structure, section order, typos and alias usage.
- About 3K entities get an **LLM paraphrase** (Ollama) for realism. These are also the LLM-parsed gold set (design decision D1).
- Real Kaggle resumes and LinkedIn JDs serve as an out-of-distribution test for the parser.

## 4. Licensing and handling rules
- Raw downloads go to `data/raw/` (git-ignored) and are **never committed or redistributed**.
- Keep `data/SOURCES.md` with each source's URL, version, download date and license.
- Attribution: "includes information from the O*NET 28.x Database (CC BY 4.0)" and "Stack Overflow Developer Survey (ODbL)".
- Data with unclear licenses (the Kaggle resumes) is used for local evaluation only.
- No real personal data enters the synthetic set. Synthetic names come from Faker (en_IN locale) and are tagged as personal data.

## 5. What is needed from the developer
| Item | Why |
|---|---|
| Kaggle account + API token (`~/.kaggle/kaggle.json`) | Download the Naukri, LinkedIn and resume datasets |
| ESCO download (email link) | ESCO needs registration. It's optional: O*NET plus manual aliases is enough for the MVP |
| Ollama install (`brew install ollama`) and `ollama pull qwen2.5:7b-instruct` (about 4.7 GB) | LLM paraphrase and gold parsing |
| About 10 GB of free disk for data and models | Currently about 58 GB free. OK |

## 6. Decisions
| Date | Decision |
|---|---|
| 2026-12-10 | Strategy approved: real distributions, synthetic entities, simulated behaviour |
| 2026-12-10 | ESCO deferred. Taxonomy = O*NET Technology Skills + hand-curated India aliases |
| 2026-12-11 | Stack Overflow survey 2026, India subset (1,309 respondents). Fitted priors committed under ODbL; see [ADR 0002](adr/0002-synthetic-data-generator.md) |
