# Data sources and attribution

Raw downloads live in `data/raw/` (git-ignored). Each download writes a `MANIFEST.json`
with its URL, SHA-256 and download time.

| Source | Version | License | Used for | Fetch |
|---|---|---|---|---|
| O*NET Software Skills + Occupation Data | 31.0 | CC BY 4.0 | Skill taxonomy enrichment (hot / in-demand flags, occupations, extra skills) | `make onet` |
| [Resume Dataset](https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset) (Kaggle, LiveCareer) | 2021 snapshot | Card says CC0; text scraped from LiveCareer, rights unclear | Local, unlabelled parser check (IT category, 120 resumes). Never committed or redistributed | `uvx --from kaggle --with six kaggle datasets download snehaanbhawal/resume-dataset -p data/raw/kaggle/resume-dataset --unzip` |
| [Stack Overflow Developer Survey](https://survey.stackoverflow.co/2026) (India subset) | 2026 | ODbL 1.0 (cells: DbCL 1.0) | Role mix, experience, skills by role and pay curve for the synthetic generator | `make so-survey` |

## Attribution

This product includes information from the O*NET 31.0 Database by the U.S. Department of
Labor, Employment and Training Administration (USDOL/ETA). Used under the CC BY 4.0 license.
O*NET is a trademark of USDOL/ETA. USDOL/ETA has not approved, endorsed, or tested these
modifications.

`data/taxonomy/skills.json` is a derived work: the curated TalentMatch seed merged with
O*NET data.

Stack Overflow Developer Survey 2026, Stack Exchange Inc. Published under the
[Open Database License (ODbL) 1.0](https://opendatacommons.org/licenses/odbl/1-0/); individual
cell contents under the Database Contents License (DbCL) 1.0.

`data/priors/market_priors.json` holds aggregate statistics derived from that survey, merged
with the hand-set assumptions in `data/priors/manual.yaml`. As a derivative database it is
made available under ODbL 1.0. The raw survey file is pinned by SHA-256 in
`talentmatch.sources.stackoverflow` and never committed.

Synthetic datasets in `data/processed/synthetic/` contain no real people: names come from
Faker (en_IN), emails use the reserved `example.com` domain and phone numbers are left empty.
