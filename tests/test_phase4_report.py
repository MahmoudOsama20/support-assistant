"""The rule for the Phase 4 test run (docs/report/phase4_test_rule.md)."""
from __future__ import annotations

import copy
import json
from typing import Any

import pytest

from eval import phase4_report as report
from eval.judge import load_case_defs
from eval.suite_run import RESULTS_DIR, ROOT
from eval.suite_score import aggregate

QUERIES = {i: c["query"] for i, c in load_case_defs().items()}


def stored(name: str = "v2-search") -> dict[str, Any]:
    return json.loads((RESULTS_DIR / f"{name}.json").read_text(encoding="utf-8"))


def improved(result: dict[str, Any]) -> dict[str, Any]:
    """The same run, but every combined question and every conversation is right."""
    after = copy.deepcopy(result)
    for row in after["cases"]:
        if row["category"] == "compound":
            row.update(passed=True, status="success")
    for conv in after["conversations"]:
        conv.update(passed=True, turns_passed=conv["n_turns"])
    after["aggregate"].update(aggregate(after["cases"], after["conversations"]))
    return after


def passed(before: dict[str, Any], after: dict[str, Any]) -> list[bool]:
    return [ok for _, ok, _ in report.check(before, after, QUERIES)]


def test_the_rule() -> None:
    before = stored()
    after = improved(before)
    assert passed(before, before) == [False, False, True, True, True] and passed(before, after) == [True] * 5
    text = report.build(before, after, None, QUERIES)
    assert "**All checks pass.**" in text and "**15 of 15** combined questions are right (before: 3 of 15)" in text

    rag = [r for r in after["cases"] if r["category"] == "rag" and r["passed"]]
    rag[0]["passed"] = False
    assert passed(before, after)[2]
    rag[1]["passed"] = False
    assert not passed(before, after)[2]


def test_an_invented_number_in_the_policy_part() -> None:
    before = stored()
    after = improved(before)
    r = next(r for r in after["raw"] if r["id"].startswith("compound"))
    r.update(action="rag+sql", status="answered", cited_doc_ids=["kb_009"], rows=[["delivered"]],
             answer="Delivered 48 days ago.\n\nThe 14 days are over, because 48 days have passed.")
    assert passed(before, after)[4]
    r["answer"] += " It costs 777 EGP."
    assert report.check(before, after, QUERIES)[4][2] == f"{r['id']} (777)"


def test_the_dev_run_opens_the_test_run() -> None:
    def dev(right: int, talks: int, split: str = "dev") -> dict[str, Any]:
        return {"meta": {"split": split}, "cases": [{"id": f"q{i}", "run": 0, "category": "compound", "passed": i < right} for i in range(10)],
                "conversations": [{"id": f"c{i}", "passed": i < talks} for i in range(12)]}

    assert report.dev_problem(dev(8, 7)) is None
    assert "only 7 of 10 combined" in str(report.dev_problem(dev(7, 12)))
    assert "only 6 of 12 conversations" in str(report.dev_problem(dev(10, 6)))
    assert "of dev" in str(report.dev_problem(dev(10, 12, "test")))


def test_the_result_goes_into_the_readme(tmp_path, monkeypatch) -> None:
    before, after, readme = tmp_path / "a.json", tmp_path / "b.json", tmp_path / "README.md"
    before.write_text(json.dumps(stored()), encoding="utf-8")
    after.write_text(json.dumps(improved(stored())), encoding="utf-8")
    old = (ROOT / "docs" / "results.md").read_text(encoding="utf-8")
    readme.write_text(old, encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["x", "--before", str(before), "--after", str(after), "--out", str(tmp_path / "out.md"),
                                     "--readme", str(readme)])
    report.main()
    report.main()  # a second time: the block is replaced, not added
    new = readme.read_text(encoding="utf-8")
    assert new.count("| **Conversations with every message right** | 4 of 18 | 18 of 18 |") == 1
    assert new.split("<!-- phase 4 result")[0] == old.split("<!-- phase 4 result")[0]
    assert new.split("<!-- end of phase 4")[1] == old.split("<!-- end of phase 4")[1]


def test_only_equal_runs_are_compared() -> None:
    after = stored()
    after["meta"]["llm_model"] = "another-model"
    with pytest.raises(SystemExit, match="llm_model"):
        report.build(stored(), after, None, QUERIES)


def test_the_percentage_of_the_order_is_not_an_invented_number() -> None:
    row = ["delivered", "2026-01-13 15:38:14", "2025-12-19", "2025-11-25 20:39:58", 2680.0, "credit_card", 2, "bed_bath_table"]
    r = {"id": "q", "action": "rag+sql", "status": "answered", "cited_doc_ids": ["kb_005"], "rows": [row], "sql": "SELECT x AS total_paid",
         "answer": "It came 25 days late.\n\nYou get 268 EGP, 10% of the order value, up to 500 EGP."}
    assert report.invented_numbers({"raw": [r]}, {"q": ""}) == {}
    r["answer"] += " Or 286 EGP."
    assert report.invented_numbers({"raw": [r]}, {"q": ""}) == {"q": ["286"]}
