"""The figures of the pages are what `docs/figures/make_figures.py` draws from the code, so a
change to the rewards or the report that moves a number fails here until they are drawn again."""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.portability

ROOT = Path(__file__).resolve().parent.parent
FIGURES = ROOT / "docs" / "figures"


def drawn() -> dict[str, str]:
    spec = importlib.util.spec_from_file_location("make_figures", FIGURES / "make_figures.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.figures()


def test_the_figures_are_what_the_code_draws():
    for name, content in drawn().items():
        on_disk = (FIGURES / name).read_text(encoding="utf-8")  # universal newlines: a checkout with CRLF reads alike
        assert on_disk == content, f"{name} is out of date: run python docs/figures/make_figures.py"


PAGES = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]
DARK = r'<source media="\(prefers-color-scheme: dark\)" srcset="([^"]+)-dark\.svg">'
PICTURE = re.compile(DARK + r'\s*<img alt="[^"]+" src="([^"]+)-light\.svg"')


def test_the_pages_show_every_figure_in_both_themes():
    shown = []
    for page in PAGES:
        text = page.read_text(encoding="utf-8")
        pictures = PICTURE.findall(text)
        assert len(pictures) == text.count("srcset="), page.name  # every picture has its dark and light version
        for dark, light in pictures:
            assert dark == light, (page.name, dark, light)
            for theme in ("dark", "light"):
                figure = (page.parent / f"{dark}-{theme}.svg").resolve()
                assert figure.parent == FIGURES.resolve() and figure.is_file(), (page.name, dark)
            shown.append(Path(dark).name)
    svgs = {name.rsplit("-", 1)[0] for name in drawn() if name.endswith(".svg")}
    assert sorted(shown) == sorted(svgs)
