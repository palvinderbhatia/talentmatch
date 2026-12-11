# ADR 0003: Behaviour simulator with logged policies, position bias and a recruiter funnel

- Status: accepted
- Date: 2026-12-11

## Context
The ranker (Phase 5) learns from interaction logs, and evaluation needs them too. There is
no public interaction data for Indian tech hiring (see [data-sources.md](../data-sources.md)),
so we simulate it from the latent ground truth of [ADR 0002](0002-synthetic-data-generator.md).
A simulator that only emits "relevant pairs" would be useless for the problems a real
recommender faces: logs biased by the policy that produced them, position bias, sparse
labels, a two-sided funnel and limited job capacity.

## Decision
1. **Time-stepped month.** Thirty simulated days before `as_of`. Each candidate visits
   `Poisson(activity_rate / 7 · seeking_intent)` times a day, never before signing up.
2. **Logged policies in experiment arms.** Candidates are bucketed by a hash of their id:
   80% `role_match_v0` (same role, location-compatible first, newest first, 10%
   exploration slots), 10% `random`, 10% `popularity`. Every event logs `model_version`
   and `experiment_arm`. The random arm exists so later work can estimate position bias
   and evaluate new rankers without the logging policy's bias.
3. **Daily candidate pools.** The pool of live jobs is rebuilt once a day, like a nightly
   index: a job posted at 3 pm reaches feeds the next morning. Filled jobs leave at once.
4. **Examination, then choice.** Slot `r` (0-based) is examined with probability
   `1/(r+1)^eta` (eta = 1). Every impression is logged; whether it was really examined is
   written only to `oracle/impressions.parquet`. Examined jobs are clicked with
   `sigmoid(U_cand - 1.2)` plus 1% irrational clicks; clicks become applications with
   `sigmoid(U_cand - 1.5 + 2·(intent - 0.5))`; some saves and dismisses.
5. **Recruiter funnel on a time-ordered queue.** Review (85% of applications, after about 2
   days) -> shortlist with `sigmoid(U_rec)` else reject -> interview if the candidate
   responds -> offer with `sigmoid(U_rec + 0.5)` -> hire with `sigmoid(U_cand + 1)` else
   the candidate declines. When hires reach `openings`, the job leaves feeds and pending
   applications are rejected.
6. **Columnar event log.** Events go straight into Arrow columns with an explicit schema,
   one Parquet row group per day, so memory stays flat. Tests validate every row of a
   test run against `InteractionEvent`.

## Calibration (laptop scale: 100K candidates, 20K jobs, 30 days)
| Metric | Value |
|---|---|
| Events | 4.09M (3.6M impressions) in about 48 s, 1.7 GB RAM |
| Feed CTR | 7.3% role_match_v0, 5.9% popularity, 3.6% random |
| CTR by position | 0.236 at slot 1 down to 0.017 at slot 10 |
| Applications per click | 35% / 30% / 24% |
| Funnel | 82.7K applications -> 16.4K shortlists -> 5.7K interviews -> 2.2K offers -> 1,963 hires |
| Jobs filled | 1,144 |

The click and apply offsets were chosen to land feed CTR in the low single digits for the
random arm; they are knobs in `SimConfig`, not facts about the market.

## Consequences
- Good: the logs carry the biases a real system has, with the truth available to check
  corrections against: examination (position-bias estimators), true utilities (oracle
  NDCG), and a randomized arm (unbiased off-policy evaluation).
- Good: deterministic for a given dataset and config (tests compare file hashes).
- Bad: behaviour depends on the same utility functions used for evaluation, so absolute
  numbers flatter any model; compare against baselines only (see ADR 0002).
- Bad: no feedback loop yet. The logging policies don't learn during the month, and
  candidates don't change their preferences. Closing the loop (retraining on the logs and
  serving the new model in an arm) belongs to Phases 7–8.
- Not modelled: recruiter-initiated outreach (the recruiter shortlist surface), search
  queries, job alerts and repeat visits to the same job's page.
