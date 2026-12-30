"""The rule for the Phase 3 test run (docs/report/phase3_test_rule.md)."""
from __future__ import annotations

import copy
import json
from typing import Any

import pytest

from eval import phase3_report as report
from eval.full_report import causes
from eval.judge import load_case_defs
from eval.suite_run import RESULTS_DIR, ROOT
from eval.suite_score import aggregate

QUERIES = {i: c["query"] for i, c in load_case_defs().items()}


def stored(name: str) -> dict[str, Any]:
    return json.loads((RESULTS_DIR / f"{name}.json").read_text(encoding="utf-8"))


def repaired(before: dict[str, Any]) -> dict[str, Any]:
    """The same run, but every question that the evidence gate refused is right."""
    after = copy.deepcopy(before)
    gate = {i for i, why in causes(before).items() if why == "gate"}
    for row in after["cases"]:
        if row["id"] in gate:
            row.update(passed=True, status="success")
    after["aggregate"].update(aggregate(after["cases"], after["conversations"]))
    return after


def test_the_rule() -> None:
    before = stored("v2-full")
    after = repaired(before)
    assert [ok for _, ok, _ in report.check(before, before, QUERIES)] == [False, True, True, True, True]
    assert all(ok for _, ok, _ in report.check(before, after, QUERIES))
    text = report.build(before, after, None, QUERIES)
    assert "**All checks pass.**" in text and "before Phase 3 to **71.0%**" in text
    assert "**Not all checks pass.**" in report.build(before, before, stored("v2-full.judge"), QUERIES)

    answer = next(r for r in after["raw"] if r.get("action") == "rag" and r["status"] == "answered")
    answer["answer"] += " It costs 777 EGP."
    invented = report.check(before, after, QUERIES)[-1]
    assert not invented[1] and invented[2] == f"{answer['id']} (777)"


def test_the_result_goes_into_the_readme(tmp_path, monkeypatch) -> None:
    before, after = tmp_path / "v2-full.json", tmp_path / "v2-search.json"
    before.write_text(json.dumps(stored("v2-full")), encoding="utf-8")
    after.write_text(json.dumps(repaired(stored("v2-full"))), encoding="utf-8")
    readme = tmp_path / "README.md"
    readme.write_text((ROOT / "docs" / "results.md").read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["x", "--before", str(before), "--after", str(after), "--out", str(tmp_path / "out.md"),
                                     "--readme", str(readme)])
    old = readme.read_text(encoding="utf-8").splitlines()
    report.main()
    report.main()  # a second time: the block is replaced, not added
    new = readme.read_text(encoding="utf-8").splitlines()
    assert "| **Right answers, end to end** | 71.0% | 80.9% |" in new
    assert sum("All five checks of the rule" in line for line in new) == 1
    start, end = (next(i for i, line in enumerate(old) if text in line) for text in ("phase 3 result, written", "end of phase 3"))
    assert new[:start + 1] == old[:start + 1] and new[-(len(old) - end):] == old[end:]


def test_only_equal_runs_are_compared() -> None:
    before = stored("v2-full")
    after = copy.deepcopy(before)
    after["meta"]["llm_model"] = "another-model"
    with pytest.raises(SystemExit, match="llm_model"):
        report.build(before, after, None, QUERIES)


def test_the_dev_run_opens_the_test_run() -> None:
    dev = stored("dev-search")
    assert "only 40 of 48" in str(report.dev_problem(dev))
    for row in dev["cases"]:
        row["passed"] = True
    assert report.dev_problem(dev) is None
    next(r for r in dev["cases"] if r["category"] == "unanswerable_kb")["status"] = "success"
    assert "without an answer" in str(report.dev_problem(dev))
    assert "48 dev questions" in str(report.dev_problem(stored("v2-full")))
