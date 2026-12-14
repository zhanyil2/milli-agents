"""The README and the pages in docs/ link to each other: every link leads to a file that exists and,
where it names a heading, to a heading of that page, as GitHub names it."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.portability

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
PAGES = [ROOT / "README.md", *sorted(DOCS.glob("*.md"))]
FENCE = re.compile(r"^```.*?^```", re.MULTILINE | re.DOTALL)
CODE = re.compile(r"`[^`\n]*`")
LINK = re.compile(
    r"\]\(<?([^)\s>]+)>?(?:\s+[\"'(][^)]*)?\)"  # [text](target) and [text](target "title")
    r"|^ {0,3}\[[^\]]+\]:\s*<?([^\s>]+)"  # [name]: target
    r"|(?:href|src|srcset)=[\"']([^\"']+)[\"']",  # <a href>, <img src>, <source srcset>
    re.MULTILINE,
)


def prose(page: Path) -> str:
    """The page without its code: a `#` in a block of code is no heading, and `](x)` in code no link."""
    return FENCE.sub("", page.read_text(encoding="utf-8"))


def anchors(page: Path) -> set[str]:
    """The names GitHub gives a page's headings: lower case, without punctuation, spaces as hyphens."""
    named = set()
    for line in prose(page).splitlines():
        if heading := re.match(r"#{1,6} +(.+?) *$", line):
            text = heading.group(1).lower()
            named.add(re.sub(r"[^\w\- ]", "", text).replace(" ", "-"))
    return named


def links(page: Path) -> list[str]:
    return [next(part for part in parts if part) for parts in LINK.findall(CODE.sub("", prose(page)))]


def broken(page: Path) -> list[str]:
    """Each link of the page that leads to no file, or names no heading of the page it leads to."""
    found = []
    for link in links(page):
        if re.match(r"[a-z]+:", link):  # https:, mailto: and the like are not checked here
            continue
        path, _, anchor = link.partition("#")
        target = (page.parent / path).resolve() if path else page
        if not target.exists():
            found.append(f"{page.name}: {link} leads to no file")
        elif anchor and (target.suffix != ".md" or anchor not in anchors(target)):
            found.append(f"{page.name}: {link} names no heading of {target.name}")
    return found


def test_every_link_between_the_pages_leads_somewhere():
    assert [problem for page in PAGES for problem in broken(page)] == []


def test_the_readme_links_to_every_page():
    linked = {(ROOT / link.partition("#")[0]).resolve() for link in links(ROOT / "README.md")}
    for page in DOCS.glob("*.md"):
        assert page.resolve() in linked, f"the README does not link to docs/{page.name}"


def test_the_anchors_are_named_as_github_names_them(tmp_path):
    page = tmp_path / "page.md"
    page.write_text(
        "# The page\n\n## `check` and `show`, set by set\n\n<summary><b>Not a heading</b></summary>\n\n"
        "```bash\n# a comment, not a heading\necho '[x](nowhere.md)'\n```\n\n"
        "See [the page](#the-page), not `[this](nowhere.md)`.\n",
        encoding="utf-8",
    )
    assert anchors(page) == {"the-page", "check-and-show-set-by-set"}
    assert links(page) == ["#the-page"]
    assert broken(page) == []
    (tmp_path / "other.md").write_text("# Other\n", encoding="utf-8")
    page.write_text(
        "# The page\n\n[a](gone.md) [b](#gone) [c](other.md#other) [d](other.md#gone) [e](other.md) "
        '[f](https://example.com/x) <a href="gone.txt">g</a>\n',
        encoding="utf-8",
    )
    assert broken(page) == [
        "page.md: gone.md leads to no file",
        "page.md: #gone names no heading of page.md",
        "page.md: other.md#gone names no heading of other.md",
        "page.md: gone.txt leads to no file",
    ]
    page.write_text(
        "# The page\n\n[a](gone.md \"a title\") [b][ref] <img src='gone.svg'> <a href='other.md#gone'>c</a>\n\n"
        "[ref]: other.md#nope\n",
        encoding="utf-8",
    )
    assert broken(page) == [
        "page.md: gone.md leads to no file",
        "page.md: gone.svg leads to no file",
        "page.md: other.md#gone names no heading of other.md",
        "page.md: other.md#nope names no heading of other.md",
    ]
    assert {"the-configuration", "check-and-show"} <= anchors(DOCS / "configuration.md")
