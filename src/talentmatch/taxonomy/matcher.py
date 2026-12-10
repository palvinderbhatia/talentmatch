"""Map free text and individual terms to canonical skill ids.

Two entry points, matching the two ways skills arrive:

* :meth:`SkillMatcher.extract`: skills mentioned in free text (resume or JD body).
  Greedy longest match over token n-grams, so "Google Cloud Platform" wins over "Google
  Cloud", and "React Native" wins over "React". It runs in O(tokens × max_ngram) with dict
  lookups, which is fast enough for the bulk parser (requirement NFR-P3).
* :meth:`SkillMatcher.lookup`: a single term known to be a skill (a structured skills
  field, an LLM parser output, an O*NET name). Falls back to fuzzy matching for typos such as
  "Kubernates" or "Postgress".

Known limitations (handled later by the ML parser, not here): negation ("no Java
experience"), and skills implied but never named.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from rapidfuzz import fuzz, process

from talentmatch.taxonomy.models import Taxonomy, TaxonomyError
from talentmatch.taxonomy.normalize import key, tokenize, variants

MatchMethod = Literal["alias", "strict", "strict_ci", "fuzzy"]


@dataclass(frozen=True, slots=True)
class SkillMention:
    skill_id: str
    surface: str  # text as it appeared
    start: int
    end: int
    method: MatchMethod


@dataclass(frozen=True, slots=True)
class SkillMatch:
    skill_id: str
    method: MatchMethod
    score: float  # 100 for exact; rapidfuzz ratio for fuzzy


class SkillMatcher:
    def __init__(
        self,
        taxonomy: Taxonomy,
        *,
        fuzzy_cutoff: float = 90.0,
        fuzzy_min_len: int = 5,
    ) -> None:
        self.taxonomy = taxonomy
        self.fuzzy_cutoff = fuzzy_cutoff
        self.fuzzy_min_len = fuzzy_min_len
        self._index: dict[tuple[str, ...], str] = {}
        self._strict: dict[tuple[str, ...], str] = {}
        self._strict_ci: dict[tuple[str, ...], str] = {}
        self._build()
        self._max_ngram = max(len(k) for k in [*self._index, *self._strict])
        self._fuzzy_choices = {" ".join(k): v for k, v in self._index.items()}

    # ------------------------------------------------------------------ index
    def _build(self) -> None:
        collisions: list[str] = []

        def put(idx: dict[tuple[str, ...], str], k: tuple[str, ...], sid: str, src: str) -> None:
            if not k:
                return
            existing = idx.get(k)
            if existing is not None and existing != sid:
                collisions.append(f"{' '.join(k)!r} -> {existing} and {sid} ({src})")
            idx.setdefault(k, sid)

        for skill in self.taxonomy.skills:
            for alias in skill.matchable_aliases():
                for v in variants(alias):
                    put(self._index, v, skill.id, "alias")
            for alias in skill.strict_aliases:
                put(self._strict, key(alias, lower=False), skill.id, "strict")
                put(self._strict_ci, key(alias), skill.id, "strict_ci")

        # A strict alias must not shadow another skill's case-insensitive alias.
        for k, sid in self._strict_ci.items():
            other = self._index.get(k)
            if other is not None and other != sid:
                collisions.append(f"{' '.join(k)!r} -> {other} (alias) and {sid} (strict)")

        if collisions:
            raise TaxonomyError("alias collisions:\n  " + "\n  ".join(sorted(set(collisions))))

    # ------------------------------------------------------------------ free text
    def extract(self, text: str) -> list[SkillMention]:
        tokens = tokenize(text)
        lowered = [t.lower for t in tokens]
        original = [t.text for t in tokens]
        mentions: list[SkillMention] = []
        i, n = 0, len(tokens)
        while i < n:
            for length in range(min(self._max_ngram, n - i), 0, -1):
                sid: str | None = self._index.get(tuple(lowered[i : i + length]))
                method: MatchMethod = "alias"
                if sid is None:
                    sid = self._strict.get(tuple(original[i : i + length]))
                    method = "strict"
                if sid is not None:
                    start, end = tokens[i].start, tokens[i + length - 1].end
                    mentions.append(SkillMention(sid, text[start:end], start, end, method))
                    i += length
                    break
            else:
                i += 1
        return mentions

    def extract_ids(self, text: str) -> list[str]:
        """Unique skill ids in order of first mention."""
        return list(dict.fromkeys(m.skill_id for m in self.extract(text)))

    # ------------------------------------------------------------------ single term
    def lookup(self, term: str, *, fuzzy: bool = True) -> SkillMatch | None:
        k = key(term)
        if not k:
            return None
        for v in variants(term):
            if (sid := self._index.get(v)) is not None:
                return SkillMatch(sid, "alias", 100.0)
        if (sid := self._strict.get(key(term, lower=False))) is not None:
            return SkillMatch(sid, "strict", 100.0)
        if (sid := self._strict_ci.get(k)) is not None:
            return SkillMatch(sid, "strict_ci", 100.0)
        query = " ".join(k)
        if fuzzy and len(query) >= self.fuzzy_min_len:
            best = process.extractOne(
                query,
                self._fuzzy_choices.keys(),
                scorer=fuzz.ratio,
                score_cutoff=self.fuzzy_cutoff,
            )
            if best is not None:
                choice, score, _ = best
                return SkillMatch(self._fuzzy_choices[choice], "fuzzy", float(score))
        return None
