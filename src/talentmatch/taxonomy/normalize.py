"""Tokenization tuned for tech skill names.

Generic NLP tokenizers break exactly the strings we care about: ``C++``, ``C#``, ``.NET``,
``Node.js``, ``ASP.NET``. This tokenizer keeps ``. + #`` inside tokens, keeps a leading dot
(``.net``), and drops a trailing dot (sentence end). Separators such as ``/ - , ( )`` split
tokens, so ``CI/CD`` -> ``ci cd`` and ``PL/SQL`` -> ``pl sql`` on both the alias side and the
text side, which keeps matching symmetric.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_TOKEN_RE = re.compile(r"\.?[A-Za-z0-9][A-Za-z0-9.+#]*")


@dataclass(frozen=True, slots=True)
class Token:
    text: str  # original casing, trailing dots stripped
    start: int  # char offset in source text
    end: int

    @property
    def lower(self) -> str:
        return self.text.lower()


def tokenize(text: str) -> list[Token]:
    tokens: list[Token] = []
    for m in _TOKEN_RE.finditer(text):
        raw = m.group()
        stripped = raw.rstrip(".")
        if stripped:
            tokens.append(Token(stripped, m.start(), m.start() + len(stripped)))
    return tokens


def key(text: str, *, lower: bool = True) -> tuple[str, ...]:
    """Normalized token tuple used as a dictionary key."""
    return tuple(t.lower if lower else t.text for t in tokenize(text))


def variants(text: str) -> set[tuple[str, ...]]:
    """Spelling variants for an alias: ``node.js`` -> {node.js, nodejs, node js}.

    Only internal dots are varied; a leading dot (``.net``) is meaningful and kept.
    """
    base = key(text)
    joined: list[str] = []
    split: list[str] = []
    for tok in base:
        head, body = (".", tok[1:]) if tok.startswith(".") else ("", tok)
        joined.append(head + body.replace(".", ""))
        parts = [p for p in body.split(".") if p]
        if head and parts:
            parts[0] = head + parts[0]
        split.extend(parts)
    return {v for v in (base, tuple(joined), tuple(split)) if v}


def slugify(text: str) -> str:
    s = text.lower().replace("+", "p").replace("#", "sharp")
    s = re.sub(r"[^a-z0-9]+", "_", s).strip("_")
    return s or "skill"
