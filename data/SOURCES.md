# Data sources and attribution

Raw downloads live in `data/raw/` (git-ignored). Each download writes a `MANIFEST.json`
with its URL, SHA-256 and download time.

| Source | Version | License | Used for | Fetch |
|---|---|---|---|---|
| O*NET Software Skills + Occupation Data | 31.0 | CC BY 4.0 | Skill taxonomy enrichment (hot / in-demand flags, occupations, extra skills) | `make onet` |

## Attribution

This product includes information from the O*NET 31.0 Database by the U.S. Department of
Labor, Employment and Training Administration (USDOL/ETA). Used under the CC BY 4.0 license.
O*NET is a trademark of USDOL/ETA. USDOL/ETA has not approved, endorsed, or tested these
modifications.

`data/taxonomy/skills.json` is a derived work: the curated TalentMatch seed merged with
O*NET data.
