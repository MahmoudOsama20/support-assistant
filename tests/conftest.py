"""Shared test setup.

Tests named ``test_real_*`` in the MASSIVE modules read the real dataset, which is not in git.
They are marked ``data`` and skipped when the download is missing, so a fresh clone (and CI)
runs the rest of the suite without it. Run ``python scripts/download_massive.py`` to enable them.
"""
from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MASSIVE_FILES = [ROOT / "data" / "massive" / f"{loc}.jsonl" for loc in ("ar-SA", "en-US")]
DATA_MODULES = {"test_dataset.py", "test_labels.py", "test_llm_baseline.py"}


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    have_data = all(p.is_file() for p in MASSIVE_FILES)
    skip = pytest.mark.skip(reason="MASSIVE not downloaded: python scripts/download_massive.py")
    for item in items:
        if item.path.name in DATA_MODULES and item.name.startswith("test_real_"):
            item.add_marker(pytest.mark.data)
            if not have_data:
                item.add_marker(skip)
