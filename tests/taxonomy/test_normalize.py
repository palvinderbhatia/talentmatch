import pytest

from talentmatch.taxonomy.normalize import key, slugify, tokenize, variants


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("C++ and C#", ("c++", "and", "c#")),
        (".NET Core", (".net", "core")),
        ("Node.js/React.js", ("node.js", "react.js")),
        ("I know Java.", ("i", "know", "java")),
        ("CI/CD, PL/SQL", ("ci", "cd", "pl", "sql")),
        ("ASP.NET MVC", ("asp.net", "mvc")),
        ("Python(3)", ("python", "3")),
        ("", ()),
    ],
)
def test_key(text: str, expected: tuple[str, ...]) -> None:
    assert key(text) == expected


def test_tokenize_offsets_point_into_source() -> None:
    text = "Skills: Node.js, C++."
    for tok in tokenize(text):
        assert text[tok.start : tok.end] == tok.text


def test_key_preserves_case_when_asked() -> None:
    assert key("Go and REST", lower=False) == ("Go", "and", "REST")


@pytest.mark.parametrize(
    ("alias", "expected"),
    [
        ("node.js", {("node.js",), ("nodejs",), ("node", "js")}),
        (".net", {(".net",)}),
        ("asp.net core", {("asp.net", "core"), ("aspnet", "core"), ("asp", "net", "core")}),
        ("python", {("python",)}),
    ],
)
def test_variants(alias: str, expected: set[tuple[str, ...]]) -> None:
    assert variants(alias) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [("C++", "cpp"), ("C#", "csharp"), ("Apache Tomcat", "apache_tomcat"), ("!!", "skill")],
)
def test_slugify(text: str, expected: str) -> None:
    assert slugify(text) == expected
