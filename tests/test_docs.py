"""Links between the documents lead somewhere, and the named modules exist."""
from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAGES = [ROOT / "README.md", *sorted((ROOT / "docs").rglob("*.md"))]


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.relative_to(ROOT).as_posix())
def test_links_lead_somewhere(page: Path) -> None:
    links = re.findall(r"\]\(([^)#\s]+)[^)]*\)", page.read_text(encoding="utf-8"))
    missing = [link for link in links if not re.match(r"https?:", link) and not (page.parent / link).exists()]
    assert not missing


@pytest.mark.parametrize("page", ["README.md", "docs/commands.md", "docs/report/technical_report.md"])
def test_commands_exist(page: str) -> None:
    text = (ROOT / page).read_text(encoding="utf-8")
    ours = {p.name for p in (ROOT / "src").iterdir() if p.is_dir()}
    names = {n for n in re.findall(r"(?:python -m |`)([a-z_]+\.[a-z_0-9]+)", text) if n.split(".")[0] in ours}
    missing = [n for n in names if not any((ROOT / "src" / n.replace(".", "/")).with_suffix(s).exists() for s in (".py", ""))]
    assert names and not missing
