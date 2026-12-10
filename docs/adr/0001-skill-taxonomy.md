# ADR 0001: Curated skill taxonomy enriched with O*NET

- Status: accepted
- Date: 2026-12-10

## Context
Skills are the strongest matching signal between resumes and JDs. Every feature (skill
coverage, Jaccard, soft matches) depends on mapping free-text mentions ("ReactJS", "k8s",
"OOPS", "ms sql") to one canonical id. Public taxonomies are either too broad (ESCO: about
14K mostly non-tech skills) or noisy (O*NET 31.0 Software Skills: 1,303 tech examples, including
legacy items like ALGOL and vendor-prefixed names like "Oracle Java").

## Decision
1. **A curated seed (`data/taxonomy/seed_skills.yaml`) is the source of truth** for ids,
   display names, categories, aliases and related skills. About 260 skills tuned to Indian tech
   JDs, including local shorthand: DSA, OOPS, LLD/HLD, VAPT.
2. **O*NET enriches, it does not define.** A build step maps O*NET examples onto seed skills
   (explicit mappings, then vendor/suffix/acronym cleaning, **no fuzzy matching**) to attach
   *Hot Technology* / *In Demand* flags and occupation codes. Unmatched O*NET items are added
   only if they are Hot Technology, development-related and present in at least 2 tech occupations.
3. **Strict aliases** for words that are also ordinary English ("Go", "R", "C", "Spring",
   "REST", "Rest Assured"): exact-case match in free text, case-insensitive only in
   single-term lookups.
4. **Collisions fail the build.** One alias maps to exactly one skill. A test checks that
   `skills.json` matches the seed's SHA-256.

## Consequences
- Good: deterministic, reviewable diffs on the YAML. Fast dictionary matcher (no ML at
  parse time). The build report shows O*NET coverage (156 of 262 seed skills have O*NET evidence).
- Bad: the seed needs manual upkeep as new tech appears. Mitigation: the build report lists
  O*NET hot technologies that are not yet in the seed, and the LLM parser (Phase 3) will log
  unmatched skill strings for review.
- Deferred: ESCO aliases and relations. Skill-embedding fallback for unseen terms.

## Alternatives considered
- **ESCO as the base**: too broad and EU-occupation-centric. Weak on modern tooling names.
- **Embedding similarity only**: no stable ids, and hard to audit ("Java" ≈ "JavaScript").
- **Fuzzy matching in the build**: rejected, because a wrong merge silently corrupts every
  downstream feature. Fuzzy matching is allowed only at lookup time, with a high cutoff.
