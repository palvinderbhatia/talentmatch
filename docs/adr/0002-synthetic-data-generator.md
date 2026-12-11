# ADR 0002: Synthetic data from survey-fitted priors and a latent ground truth

- Status: accepted
- Date: 2026-12-11

## Context
No public dataset has Indian tech candidates, jobs and the interactions between them
(see [data-sources.md](../data-sources.md)). We need synthetic data that is (a) realistic
enough that models learn something transferable, (b) reproducible, and (c) comes with a
known "true" fit for every candidate–job pair, so ranking quality can be measured against
the truth and not only against biased logs (requirement FR-M1, decision D5).

## Decision
1. **Priors are fitted from real data where it exists.** The Stack Overflow Developer
   Survey 2026, India subset (1,309 respondents), gives the role mix, experience curve,
   skills by role and the pay curve. The fitted result is a small committed artifact,
   `data/priors/market_priors.json`; the 120 MB survey stays in `data/raw/` (git-ignored),
   pinned by its SHA-256.
2. **Assumptions are explicit and separate.** `data/priors/manual.yaml` holds everything
   the survey can't tell us (cities, notice periods, company types) or tells us with a
   bias for this market (it over-represents remote workers, full-stack developers and
   senior people). A test fails if the YAML changes without refitting.
3. **Thin groups borrow strength hierarchically.** Skill frequencies shrink role → role
   group (web, data, infra, quality, product) → India-wide, with weight `k/(n+k)` at each
   level. Pay is `log(LPA) = a + b·log1p(years) + role offset`, fitted after dropping
   implausible answers and trimming 2.5σ residuals; role offsets shrink toward 0.
4. **Latent truth first, observed record second.** Each entity is sampled as hidden truth
   (true skill levels, true experience band, real budget, walk-away pay, brand,
   selectivity), then rendered into the public schema with noise: candidates omit about
   23% of their skills and pad about 7% of their list; jobs post a narrower experience
   band and, when they disclose pay at all (55%), a band below their budget.
5. **Two utilities on a logit scale.** `U_cand` (skill fit, pay uplift, location, brand,
   company-type preference, seniority gap) and `U_rec` (required-skill fit, nice-to-have
   fit, experience fit, notice period, ability, selectivity), each with per-pair noise from
   a hash of the ids. Two-sided relevance is `σ(U_cand)·σ(U_rec)`.
6. **Per-entity random streams** (`default_rng([seed, kind, index])`). Candidate 17 is the
   same at any scale; generation can be parallelized without changing output; Parquet bytes
   are identical across runs (checked in tests via the manifest's checksums).
7. **Access tiers on disk.** `public/` (models may read), `pii/` (never a feature),
   `oracle/` (simulator and offline evaluation only).

## Consequences
- Good: oracle metrics (NDCG against true utility) become possible; position-bias and
  logging-policy effects can be demonstrated because we know the counterfactual.
- Good: at laptop scale (2K companies, 20K jobs, 100K candidates) generation takes about
  65 s and 1.7 GB of RAM; output is about 11 MB of Parquet.
- Good: per candidate, the best job's match probability has a median of about 0.48, the
  10th best about 0.27 and the median job about 0.02. Good matches stand out, so ranking
  quality is measurable.
- Bad: the utility functions encode our beliefs about what matters. A model can score well
  here by rediscovering those beliefs. Mitigation: noise terms, hidden attributes the
  public records don't expose (ability, walk-away pay, selectivity), and reporting against
  baselines, never absolute numbers.
- Bad: the survey under-represents QA, analysts and product managers (2–17 respondents).
  Their skills lean on hand-set anchor skills. Revisit if Naukri job data (Kaggle) is added.
- Not yet: resume and JD **text** (Phase 3, with the parser) and the **behaviour simulator**
  that turns utilities into impressions, clicks, applications and recruiter actions.
