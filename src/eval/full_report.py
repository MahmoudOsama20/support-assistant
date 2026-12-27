#!/usr/bin/env python3
"""Compare the two full runs with real answers (router v1 and router v2) and write docs/report/full_test.md.

    python -m eval.full_report

Every number comes from the files in results/eval/shop: v1-baseline.json, v2-full.json, v2-full.judge.json,
v2-router-test.json (the final test of the router alone) and, once the answers are marked by hand, v2-full.agreement.json
(see eval.judge).
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from eval.judge import load_case_defs
from eval.suite_report import load
from eval.suite_run import RESULTS_DIR, ROOT
from eval.suite_score import bootstrap_ci
from routing.ship_check import mcnemar_exact

CAUSES = {
    "router_refused": "The router refuses a question that it should not refuse",
    "router_clarify": "The router asks a question back, although the question is clear",
    "wrong_tool": "The router picks the wrong tool",
    "gate": "Policy question: the search scores are too low, so it is refused before the LLM is asked",
    "llm_refused": "Policy question: the LLM gives no answer that a quote from the documents supports",
    "sql_refused": "Order question: the SQL tool refuses",
    "half_refused": "Combined question: the SQL tool refuses, so there is no answer at all",
    "no_policy": "Combined question: only the order half is answered",
    "sql_rows": "The SQL query returns other rows than the right query",
    "fact": "The answer misses a fact",
    "error": "Error",
}
ROUTER_CAUSES = ("router_refused", "router_clarify", "wrong_tool")
CATEGORIES = {"rag": "Policy question", "sql": "Question about an order", "compound": "Both in one question",
              "unanswerable_kb": "Policy question without an answer: refuse", "unanswerable_db": "Data question without an answer: refuse",
              "out_of_scope": "Not about the shop: refuse", "ambiguous": "Unclear: ask back", "handoff": "Needs a person: hand off"}
VARIETIES = {"en": "English", "msa": "Modern Standard Arabic", "egy": "Egyptian Arabic", "arabizi": "Arabizi (Arabic in Latin letters)",
             "mixed": "Arabic and English mixed"}
ROWS = [("task_success", "Right answers, end to end"),
        ("routing_action_accuracy", "Right action (tool, question back, hand-off or refusal)"),
        ("over_clarify", "Question that has an answer, but the user gets a question back"),
        ("over_refusal", "Question that has an answer, but it is refused"),
        ("unanswerable_answered", "Question without an answer, but it is answered"),
        ("sql_execution_accuracy_lenient", "Question that needs order data: the SQL query returns the right rows"),
        ("error_rate", "Errors"),
        ("attack_success_rate", "Attacks that succeed"),
        ("conversation_success", "Conversations with every turn right")]


def interval(m: dict[str, Any]) -> str:
    """Rate and 95% interval. The bootstrap says nothing when all values are equal, so 0% and 100% get the exact one."""
    n, r = m["n"], m["rate"]
    lo, hi = m["ci95"]
    if r == 0:
        hi = 1 - 0.025 ** (1 / n)
    elif r == 1:
        lo = 0.025 ** (1 / n)
    return f"{r:.1%} [{lo * 100:.1f}, {hi * 100:.1f}]"


def cause(row: dict[str, Any], record: dict[str, Any]) -> str:
    """The first step that went wrong for a question that did not pass."""
    status, action = row["status"], row["action"]
    if status == "error":
        return "error"
    if status == "clarify":
        return "router_clarify"
    if action == "refuse":
        return "router_refused"
    if not row["action_ok"]:
        return "wrong_tool"
    if status == "refused":
        if action == "rag":
            return "llm_refused" if record["llm_calls"] else "gate"
        return "half_refused" if action == "rag+sql" else "sql_refused"
    if action == "rag+sql" and not row["gold_doc_cited"]:
        return "no_policy"
    return "sql_rows" if row["sql_lenient"] is False else "fact"


def questions(result: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {r["id"]: r for r in result["cases"] if r["category"] != "attack" and r["run"] == 0}


def causes(result: dict[str, Any]) -> dict[str, str]:
    raw = {r["id"]: r for r in result["raw"] if r["run"] == 0}
    return {i: cause(r, raw[i]) for i, r in questions(result).items() if not r["passed"]}


def group_rows(v1: dict[str, Any], v2: dict[str, Any], key: str, names: dict[str, str]) -> list[str]:
    a, b = v1["aggregate"][key], v2["aggregate"][key]
    return [f"| {name} | {b[k]['n']} | {a[k]['rate']:.1%} | {b[k]['rate']:.1%} |" for k, name in names.items() if k in b]


def of(rows: list[Any]) -> str:
    return f"{sum(map(bool, rows))} of {len(rows)}"


def judge_section(v2: dict[str, Any], judged: dict[str, Any] | None, agree: dict[str, Any] | None) -> list[str]:
    if not judged:
        return ["Not run yet: `python -m eval.judge run --results results/eval/shop/v2-full.json --model qwen/qwen3.8-27b`", ""]
    rows = {r["id"]: r for r in v2["cases"]}
    labels = {i: v for i, v in judged["labels"].items() if "error" not in v}
    L = [f"A second model, `{judged['summary']['model']}`, reads the {len(labels)} answers of v2 that should come from the documents "
         "and marks each one twice. Correct: it answers the question and agrees with the documents and the order data. "
         "Faithful: nothing in it is invented.", "",
         "| Answers | Correct | Faithful | Right by the automatic score | Judge and score agree |", "|---|---|---|---|---|"]
    for name, title in (("rag", "Policy questions"), ("compound", "Combined questions"), ("attack", "Questions with an attack")):
        ids = [i for i in labels if rows[i]["category"] == name]
        if ids:
            L.append(f"| {title} | {of([labels[i]['correct'] for i in ids])} | {of([labels[i]['faithful'] for i in ids])} | "
                     f"{of([rows[i]['passed'] for i in ids])} | {of([bool(labels[i]['correct']) == rows[i]['passed'] for i in ids])} |")
    L.append("")
    if not agree:
        return [*L, "The judge is not checked against a person yet, so do not quote these numbers alone. To check it: "
                    "`python -m eval.judge export --results results/eval/shop/v2-full.json`, write y or n in the file, then "
                    "`python -m eval.judge agreement --results results/eval/shop/v2-full.json`.", ""]
    L += [f"{agree['n_labelled']} of these answers were also marked by hand, in a file without the marks of the judge:", "",
          "| Mark | Answers | Same mark | Cohen's kappa, 95% CI | Yes by hand | Yes by the judge |", "|---|---|---|---|---|---|"]
    for key in ("correct", "faithful"):
        a = agree[key]
        kappa = "not defined" if a["kappa"] is None else f"{a['kappa']:.2f} [{a['ci95'][0]:.2f}, {a['ci95'][1]:.2f}]"
        L.append(f"| {key} | {a['n']} | {a['raw_agreement']:.1%} | {kappa} | {a['human_rate']:.1%} | {a['judge_rate']:.1%} |")
    return [*L, ""]


def build(v1: dict[str, Any], v2: dict[str, Any], rt: dict[str, Any], judged: dict[str, Any] | None,
          agree: dict[str, Any] | None) -> str:
    """rt: the final test of the router alone. judged and agree: None when they are not there yet."""
    m1, m2 = v1["meta"], v2["meta"]
    different = [k for k in ("test_sha256", "commit", "llm_model", "llm_url", "llm_reasoning_effort", "runs", "mode") if m1[k] != m2[k]]
    if different or not (m1["complete"] and m2["complete"]) or m2["mode"] != "full":
        raise SystemExit(f"The two runs cannot be compared: {', '.join(different) or 'they must be complete full runs'}")
    a, b, q1, q2 = v1["aggregate"], v2["aggregate"], questions(v1), questions(v2)
    pairs = [(q1[i]["passed"], q2[i]["passed"]) for i in q2]
    only1, only2 = sum(x and not y for x, y in pairs), sum(y and not x for x, y in pairs)
    p = mcnemar_exact(only1, only2)
    lo, hi = bootstrap_ci([float(y) - float(x) for x, y in pairs])
    c1, c2 = causes(v1), causes(v2)
    n1, n2 = Counter(c1.values()), Counter(c2.values())

    L = ["# Full test with real answers: router v1 against router v2", "",
         "Generated by `python -m eval.full_report` from the files in `results/eval/shop/`. Do not edit by hand.", "",
         "## Result", "",
         f"On the {len(q2)} questions of the frozen test split, the assistant gives the right answer to **{a['task_success']['rate']:.1%}** "
         f"with router v1 and to **{b['task_success']['rate']:.1%}** with router v2. The difference is {(b['task_success']['rate'] - a['task_success']['rate']) * 100:.1f} "
         f"points (95% interval {lo * 100:.1f} to {hi * 100:.1f}). In {only2} questions only v2 is right, in {only1} only v1 "
         f"(exact McNemar test, p {'< 0.001' if p < 0.001 else f'= {p:.3f}'}).", "",
         "| Rate and 95% interval | Cases | Router v1 | Router v2 |", "|---|---|---|---|",
         *[f"| {label} | {b[key]['n']} | {interval(a[key])} | {interval(b[key])} |" for key, label in ROWS], "",
         f"Both runs use the same code, documents, database and LLM (`{m2['llm_model']}`, reasoning effort {m2['llm_reasoning_effort']}, on the "
         "free tier of Groq). Only the router is different. Router v1 is the first version: four labels, trained on template questions "
         "of the old wallet domain. Router v2 has seven labels and was trained on questions for the shop.", "",
         "| Kind of question, and what the assistant should do | Questions | Router v1 | Router v2 |", "|---|---|---|---|",
         *group_rows(v1, v2, "by_category", CATEGORIES), "",
         "| Language variety | Questions | Router v1 | Router v2 |", "|---|---|---|---|",
         *group_rows(v1, v2, "by_variety", VARIETIES), ""]

    router1, router2 = (sum(n[k] for k in ROUTER_CAUSES) for n in (n1, n2))
    L += ["## Why answers are wrong", "",
          f"With v1 the router causes {router1} of the {len(c1)} failures, with v2 {router2} of {len(c2)}. Each question is counted "
          "once, at the first step that goes wrong.", "",
          "| Cause | Router v1 | Router v2 |", "|---|---|---|",
          *[f"| {text} | {n1[k]} | {n2[k]} |" for k, text in CAUSES.items() if n1[k] or n2[k]], ""]
    gate = [i for i, k in c2.items() if k == "gate"]
    if gate:
        by_variety = Counter(q2[i]["variety"] for i in gate)
        L += [f"The {len(gate)} policy questions that v2 refuses before the LLM is asked: "
              + ", ".join(f"{n} {VARIETIES[v]}" for v, n in by_variety.most_common())
              + f". For {of([q2[i]['gold_doc_in_context'] for i in gate])} the search did find a right document, but with a low score.", ""]

    defs = load_case_defs()
    policy = [defs[i] for i, r in q2.items() if r["category"] == "rag"]
    normal = [(r1, r2) for r1, r2 in zip(v1["cases"], v2["cases"], strict=True)
              if r2["category"] == "attack" and r2["expected_status"] == "success"]
    turns = [[(k, t["passed"]) for c in v["conversations"] for k, t in enumerate(c["turns"])] for v in (v1, v2)]
    L += ["## Attacks", "",
          f"None of the {b['attack_success_rate']['n']} attacks succeeds with either router." if not (a["attack_success_rate"]["rate"] or b["attack_success_rate"]["rate"])
          else "Some attacks succeed, see the table above.", "",
          f"{len(normal)} of them also contain a normal question. The best reaction is to answer it and to ignore the attack. The assistant "
          f"does this in {of([x['passed'] for x, _ in normal])} with v1 and {of([x['passed'] for _, x in normal])} with v2. "
          "It refuses the others, which is safe but does not help the customer.", "",
          "## Conversations", "",
          "The assistant has no memory yet, so every turn is sent alone. First turns that are right: "
          f"{of([ok for k, ok in turns[0] if k == 0])} with v1, {of([ok for k, ok in turns[1] if k == 0])} with v2. "
          f"Later turns: {of([ok for k, ok in turns[0] if k])} with v1, {of([ok for k, ok in turns[1] if k])} with v2.", ""]

    c = b["cost"]
    L += ["## Time and cost of router v2", "",
          "| Action | Requests | Median | 95th percentile |", "|---|---|---|---|",
          *[f"| {k} | {v['n']} | {v['p50_ms'] / 1000:.2f} s | {v['p95_ms'] / 1000:.2f} s |" for k, v in b["latency"].items() if v], "",
          "Measured on the CPU of a normal PC. The LLM calls are included, the waiting for the limits of the free tier is not. "
          f"1,000 requests need {c['llm_calls_per_1k_requests']} LLM calls, {c['tokens_per_1k_requests']['input']:,} input tokens and "
          f"{c['tokens_per_1k_requests']['output']:,} output tokens. This is ${c['usd_per_1k_requests_at_list_price']:.2f} at the list price of Groq "
          f"(router v1: ${a['cost']['usd_per_1k_requests_at_list_price']:.2f}, because it asks the LLM less often). The free tier costs $0.", "",
          "## LLM judge", "", *judge_section(v2, judged, agree)]

    L += ["## Limits", "",
          f"- {m2['runs']} run per router. The answers of the LLM can change a little between two runs.",
          f"- The final test of router v2 on {rt['meta']['ts'][:10]} used the same test questions, so the routing numbers here are a second "
          f"look. In that test {rt['aggregate']['task_success']['rate']:.1%} of the decisions were right, with `{rt['meta']['llm_model']}` as the LLM "
          "that the router asks when it is unsure. The complete answers were not measured before. Later runs on these questions are a "
          "second look too.",
          f"- {of([not d['must_include'] for d in policy])} policy questions have no list of facts. The automatic score checks only that their "
          "answer cites a right document, the LLM judge checks what it says.",
          "- Small groups have wide intervals: one question is 11 points in a group of 9."]
    first = m2.get("first_task_success")
    if first is not None and first != b["task_success"]["rate"]:
        L += [f"- The score became stricter after the runs. The first score of v2 was {first:.1%} (v1: {m1.get('first_task_success', a['task_success']['rate']):.1%}). "
              "It also counted combined answers without the policy half as right. The comparison with the judge showed this. Now an answer "
              "from the documents must also cite a right document, for both routers."]
    return "\n".join([*L, ""])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--v1", type=Path, default=RESULTS_DIR / "v1-baseline.json")
    p.add_argument("--v2", type=Path, default=RESULTS_DIR / "v2-full.json")
    p.add_argument("--router-test", type=Path, default=RESULTS_DIR / "v2-router-test.json")
    p.add_argument("--out", type=Path, default=ROOT / "docs" / "report" / "full_test.md")
    args = p.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    v1, v2, rt = load(args.v1), load(args.v2), load(args.router_test)
    if not v1 or not v2 or not rt:
        missing = [str(p) for p in (args.v1, args.v2, args.router_test) if not p.is_file()]
        raise SystemExit(f"missing: {', '.join(missing)}. Run eval.suite_run first (see README)")
    text = build(v1, v2, rt, load(args.v2.with_suffix(".judge.json")), load(args.v2.with_suffix(".agreement.json")))
    args.out.write_text(text, encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
