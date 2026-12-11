# ADR 0004: Synthetic resume text with span-level gold labels

- Status: accepted
- Date: 2026-12-11

## Context
Phase 3 builds the resume parser. To measure it we need resumes whose correct parse is
known exactly. Real resumes (the Kaggle LiveCareer set) have no labels, are US-style and
mostly not software roles. The synthetic candidates of [ADR 0002](0002-synthetic-data-generator.md)
were structured records with no text.

## Decision
1. **Render the observed profile, not the latent one.** A parser can only recover what the
   resume claims, so gold labels are the candidate's claimed skills, stated experience,
   CTC and notice period. (How claims differ from the truth is a separate, later problem.)
2. **Build text and labels together.** The renderer appends text piece by piece and records
   the character span of every skill mention as it writes it, so labels are exact by
   construction. Tests check `text[start:end] == surface` for every span.
3. **Variation that matters to parsers:** four layouts (`naukri` with Key Skills and a
   Personal Details block, `classic` with grouped skills, `compact`, `fresher` with
   projects); shuffled sections; varied headings and date formats; skills written via
   taxonomy aliases with casing variants; about 15% of claimed skills appear only inside
   experience bullets; occasional typos.
4. **Deliberate traps.** About 18% of resumes say "currently learning X" for a skill the
   candidate doesn't claim. These are labelled `claimed: false`.
5. **Skill-neutral boilerplate.** Bullet topics and headings must not contain any taxonomy
   skill; a test runs the matcher over all template text. (An early version said
   "Maintained Kubernetes clusters" without labelling Kubernetes.)
6. **Storage.** Text holds names and emails, so it goes to `documents/resumes.parquet`. The
   answer key goes to `oracle/resume_annotations.parquet`.

## Consequences
- Dictionary-matcher baseline on 10K resumes: **recall 0.996, precision 0.957**. All misses
  of precision are traps, job titles ("ML Engineer" -> machine learning) and degree fields
  ("MBA in Statistics"). A Phase 3 parser must raise precision without losing recall.
- 100K resumes render in about 24 s (about 880 characters each, about 17 MB).
- Bad: template text is short and regular compared with real resumes (Kaggle IT resumes
  average about 7,200 characters). Planned: an LLM rewrite of about 3K resumes (Ollama),
  re-labelled by checking which gold surfaces survive, plus the Kaggle IT resumes as an
  unlabelled out-of-distribution check.
- Real-data ambiguity seen already: "IOS" in Kaggle IT resumes usually means Cisco IOS, not
  Apple iOS.
