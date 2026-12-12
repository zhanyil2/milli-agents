"""The README's figures are what `docs/figures/make_figures.py` draws from the code, so a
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


def test_the_readme_shows_every_figure_in_both_themes():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    pictures = re.findall(
        r'srcset="docs/figures/([a-z-]+)-dark\.svg">\s*<img alt="[^"]+" src="docs/figures/\1-light\.svg"', readme
    )
    svgs = {name.rsplit("-", 1)[0] for name in drawn() if name.endswith(".svg")}
    assert sorted(pictures) == sorted(svgs)
