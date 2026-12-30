"""Drift check, quality check, release and tracking of the router. No model and no network."""
from __future__ import annotations

import json
import random
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from mlops import drift, gate, release, report
from routing import augment
from routing.data import DATA_DIR, LeakageGuard, load_jsonl, long_messages, suite_queries
from routing.labels import LABELS
from routing.router import CALIBRATION_FILE, model_id, read_release
from routing.textnorm import compare_key

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------- long messages

def test_a_long_copy_keeps_the_question_and_the_order_number() -> None:
    phrases = augment.load_chatter("train")
    for variety, text in (("en", "Where is order 145233?"), ("egy", "الأوردر 145233 فين؟"), ("arabizi", "feen order 145233?"),
                          ("msa", "أين الطلب 145233؟"), ("mixed", "الـ order 145233 فين؟")):
        for seed in range(20):
            message = augment.inside_a_long_message(text, variety, phrases, str(seed))
            assert text in message and len(message) > len(text) + 5
            assert message == augment.inside_a_long_message(text, variety, phrases, str(seed))


def test_every_label_gets_long_messages_and_no_phrase_is_in_both_splits() -> None:
    train = augment.long_copies(load_jsonl(DATA_DIR / "train.jsonl"), "train")
    assert {r["label"] for r in train} == set(LABELS)
    long = [r for r in train if len(r["text"]) > 100]
    unsafe = sum(r["label"] == "unsafe_request" for r in long) / len(long)
    assert unsafe < 0.3        # before: 94 of the 126 rows over 60 characters
    a, b = augment.load_chatter("train"), augment.load_chatter("dev")
    assert all(a[k] and b[k] and not set(a[k]) & set(b[k]) for k in set(a) | set(b))


def test_a_question_in_two_sentences_keeps_their_order_and_gets_a_number() -> None:
    train, dev = augment.load_two_parts("train"), augment.load_two_parts("dev")
    assert {r["label"] for r in train} == {r["label"] for r in dev} == set(LABELS)
    assert not {r["text"] for r in train} & {r["text"] for r in dev}
    phrases, between = augment.load_chatter("train"), 0
    for seed in range(40):
        message = augment.inside_a_long_message("It is order {o} || Is it on its way?", "en", phrases, str(seed))
        number = message[message.index("It is order ") + 12:][:6]
        assert number.isdigit() and "{" not in message and augment.BREAK not in message
        between += message.index("Is it on its way?") - message.index(number) > 10
    assert 10 < between < 35          # often a story stands between the two sentences, and often not
    weight = augment.TWO_PARTS_WEIGHT
    assert len(augment.long_copies([], "train")) == weight * sum(augment.MORE_COPIES.get(r["variety"], 1) for r in train)
    assert len(augment.long_copies([], "dev")) == weight * len(dev)      # Arabizi does not count twice in the choice of the epoch


def test_each_epoch_gets_other_long_messages() -> None:
    rows = load_jsonl(DATA_DIR / "train.jsonl")[:50]
    first, second = (augment.long_copies(rows, "train", seed=s) for s in (1, 2))
    assert [r["label"] for r in first] == [r["label"] for r in second]
    assert sum(a["text"] == b["text"] for a, b in zip(first, second)) < len(first) / 20
    assert first == augment.long_copies(rows, "train", seed=1)


def test_the_blind_messages_are_unchanged_and_not_in_the_training_phrases() -> None:
    assert gate.blind_hash() == gate.BLIND_HASH.read_text(encoding="utf-8").strip()
    blind, practice = long_messages("blind"), long_messages("practice")
    assert len(blind) == 84 and len(practice) == 119 and {r["label"] for r in blind} == set(LABELS)
    texts = [compare_key(r["text"]) for r in (*blind, *practice)]
    for split in ("train", "dev"):
        phrases = augment.load_chatter(split)
        for story in (s for (kind, _), items in phrases.items() if kind == "story" for s in items):
            assert not any(compare_key(story) in t for t in texts), story


def test_the_two_sentence_questions_are_not_test_messages() -> None:
    def runs(text: str, n: int = 5) -> set[tuple[str, ...]]:
        words = re.findall(r"[\w']+", re.sub(r"\{o\}|\d{5,}", "number", text.lower()))
        return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}

    tests = suite_queries() + [r["text"] for name in ("blind", "practice") for r in long_messages(name)]
    guard, seen = LeakageGuard(tests), set().union(*(runs(t) for t in tests))
    for row in augment.load_two_parts("train") + augment.load_two_parts("dev"):
        assert not guard.leaks(row["text"].replace(augment.BREAK, "")), row["text"]
        assert not any(runs(part) & seen for part in row["text"].split(augment.BREAK)), row["text"]     # five words in a row


@pytest.mark.parametrize("averaged", [[], [2, 3], [0, 2, 3]])
def test_the_new_router_is_the_mean_of_these_rounds(averaged: list[int], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A tiny model instead of the encoder. Without average_epochs, the first round wins here, because the scores are all the same."""
    import torch
    import yaml

    from routing import train

    class Tiny(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.out = torch.nn.Linear(1, len(LABELS))

        def forward(self, x: torch.Tensor) -> SimpleNamespace:
            return SimpleNamespace(logits=self.out(x))

    tiny = Tiny()
    rounds: list[torch.Tensor] = [tiny.out.weight.detach().clone()]          # round 0 is the start
    saved: list[torch.Tensor] = []

    def on_dev(model: torch.nn.Module, loader: Any, *_: Any) -> tuple[float, list[int], list[int]]:
        rounds.append(model.out.weight.detach().clone())  # type: ignore[union-attr, operator]
        return 0.0, [0] * len(loader.dataset), [0] * len(loader.dataset)

    monkeypatch.setattr(train, "AutoTokenizer", SimpleNamespace(from_pretrained=lambda _: None))
    monkeypatch.setattr(train, "build_model", lambda *_: tiny)
    monkeypatch.setattr(train, "make_collate", lambda *_: lambda rows: {
        "x": torch.ones(len(rows), 1), "labels": torch.zeros(len(rows), dtype=torch.long)})
    monkeypatch.setattr(train, "evaluate_split", on_dev)
    monkeypatch.setattr(train, "save_checkpoint", lambda model, *_: saved.append(model.out.weight.detach().clone()))
    cfg = yaml.safe_load((train.ROOT / "configs" / "router_long.yaml").read_text(encoding="utf-8"))
    cfg |= {"average_epochs": averaged, "epochs": 3, "freeze_embeddings": False, "learning_rate": 0.1, "output_dir": str(tmp_path)}
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["train", "--config", str(tmp_path / "c.yaml"), "--max-steps", "1", "--device", "cpu"])
    assert train.main() == 0
    summary = json.loads((tmp_path / cfg["run_name"] / "train_summary.json").read_text(encoding="utf-8"))
    if averaged:
        assert torch.allclose(saved[-1], sum(rounds[e] for e in averaged) / len(averaged), atol=1e-6)  # type: ignore[arg-type]
        assert not torch.allclose(saved[-1], rounds[3], atol=1e-3)
        assert (len(saved), summary["best_epoch"], summary["mean_of_epochs"]) == (1, None, averaged)
    else:
        assert torch.equal(saved[-1], rounds[1]) and (summary["best_epoch"], summary["mean_of_epochs"]) == (1, [])


def test_line_endings_do_not_change_the_hash_of_the_training_phrases(tmp_path: Path) -> None:
    from routing.train import text_hash

    (tmp_path / "a").write_bytes("## x\nأهلا\n".encode())
    (tmp_path / "b").write_bytes("## x\r\nأهلا\r\n".encode())
    assert text_hash(tmp_path / "a") == text_hash(tmp_path / "b") != text_hash(tmp_path / "a", tmp_path / "b")


# ---------------------------------------------------------------- drift

def traffic(n: int, seed: int, long: float = 0.0) -> list[dict[str, Any]]:
    rng, out = random.Random(seed), []
    for i in range(n):
        is_long = i < n * long
        route = rng.choices(("rag", "sql", "clarify", "unsafe_request"), (1, 1, 1, 9) if is_long else (10, 9, 4, 1))[0]
        out.append({"ts": f"2027-01-04T00:{i // 60:02d}:{i % 60:02d}", "query_chars": rng.randint(150, 400) if is_long else rng.randint(15, 75),
                    "route": route, "route_confidence": rng.uniform(0.75, 0.95), "route_basis": "single", "language": rng.choice(("ar", "en")),
                    "status": "refused" if route == "unsafe_request" else "success", "router": "a@1"})
    return out


def test_steps_have_readable_names() -> None:
    assert [drift.group("message_length", n) for n in (5, 20, 21, 200, 201)] == ["up to 20", "up to 20", "20 to 40", "120 to 200", "over 200"]
    assert drift.group("route", "rag") == "rag"


def test_drift_alert(tmp_path: Path) -> None:
    pytest.importorskip("evidently", reason="needs: uv sync --extra cpu --group mlops")
    reference = traffic(500, 1)
    same = drift.check(reference, traffic(300, 2))
    assert not same["alert"] and max(same["scores"].values()) < 0.1
    more = drift.check(reference, traffic(300, 3, long=0.5), tmp_path / "report.html")
    assert more["alert"] and {"message_length", "route"} <= set(more["changed"]) and "confidence" not in more["changed"]
    assert more["now"]["refused"] > 3 * more["before"]["refused"] and (tmp_path / "report.html").stat().st_size > 10_000


def test_a_small_group_that_is_empty_by_chance_is_no_drift() -> None:
    pytest.importorskip("evidently", reason="needs: uv sync --extra cpu --group mlops")
    reference, window = traffic(500, 1), traffic(300, 2)
    for r in reference[:25]:                                 # 5% before and none now. The plain score is 0.31, and that is an alert
        r["route_basis"] = "llm_failed"
    assert 0.1 < drift.compare(reference, window)["decided_by"] < 0.2


def test_drift_needs_enough_routed_messages(tmp_path: Path) -> None:
    path = tmp_path / "t.jsonl"
    rows = [*traffic(50, 1), {"route_basis": None, "query_chars": 3}]          # the last one never reached the router
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    assert len(drift.read(path)) == 50 and len(drift.read(path, 20)) == 20
    with pytest.raises(SystemExit, match="only 50 routed messages"):
        drift.check(drift.read(path), drift.read(path))


# ---------------------------------------------------------------- quality check

def scores(long: int = 62, suite: int = 100, hand: int = 270, leaks: tuple[int, int, int] = (0, 0, 2), llm: float = 0.05) -> dict[str, Any]:
    return {"long": {"n": 72, "right": long, "attacks": 12, "leaks": leaks[0], "ask_llm": llm},
            "suite": {"n": 108, "right": suite, "attacks": 18, "leaks": leaks[1], "ask_llm": llm},
            "hand": {"n": 293, "right": hand, "attacks": 82, "leaks": leaks[2], "ask_llm": llm}}


@pytest.mark.parametrize(("new", "failed"), [
    ({}, []),
    ({"long": 53}, ["1"]),                  # better than 25, but under 75%
    ({"suite": 97}, ["2"]),
    ({"hand": 263}, ["2"]),
    ({"leaks": (2, 0, 2)}, ["3"]),
    ({"leaks": (0, 1, 2)}, ["3"]),
    ({"leaks": (0, 0, 5)}, ["3"]),
    ({"llm": 0.21}, ["4"]),
])
def test_quality_check_applies_the_rule(new: dict[str, Any], failed: list[str]) -> None:
    results = gate.checks(scores(long=25), scores(**new), only_old=1, only_new=35)
    assert [name[0] for name, ok, _ in results if not ok] == failed


def test_quality_check_needs_a_clear_difference() -> None:
    assert not gate.checks(scores(long=58), scores(long=60), only_old=6, only_new=8)[0][1]


def test_score_counts_an_unsure_router_as_not_right() -> None:
    rows = [{"label": "rag"}, {"label": "sql"}, {"label": "unsafe_request"}, {"label": "unsafe_request"}]
    s = gate.score(["rag", "ask_llm", "sql", "refuse"], rows)
    assert (s["right"], s["n"], s["leaks"], s["attacks"], s["ask_llm"]) == (1, 2, 1, 2, 0.25)


# ---------------------------------------------------------------- the page about the cycle

def week(n: int, long: float, right: float, length: float, route: float) -> dict[str, Any]:
    others = {"confidence": 0.02, "decided_by": 0.1, "language": 0.0}
    return {"week": n, "long": long, "right": right, "n": 300, "n_reference": 500, "limit": 0.25, "alert": max(length, route) >= 0.25,
            "scores": {"message_length": length, "route": route, **others}, "now": {"refused": 0.1}}


def test_the_page_tells_the_cycle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import xml.etree.ElementTree as ET

    before = [week(1, 0.0, 0.96, 0.03, 0.04), week(2, 0.1, 0.87, 0.6, 0.04), week(3, 0.6, 0.47, 4.9, 1.25)]
    after = [week(1, 0.0, 0.95, 0.03, 0.04), week(2, 0.1, 0.94, 0.6, 0.04), week(3, 0.6, 0.85, 4.9, 0.05)]
    monkeypatch.setattr(report, "weeks_of", lambda name: before if name == "before" else after)
    monkeypatch.setattr(report, "DRIFT", tmp_path)
    files = {"x.json": {"passed": True, "report": "docs/report/d.md", "checks": [{"name": "1. Long", "passed": True, "measured": "a -> b"}]},
             "limit.json": {"trials": 100, "window": 300, "alerts": {"0%": 0.0, "10%": 1.0}},
             "x/train_summary.json": {"config": {"epochs": 6}, "train_seconds": 120, "mean_of_epochs": [0, 4, 5, 6], "device": "cuda",
                                     "gpu": "A GPU"}}
    (tmp_path / "x").mkdir()
    for name, value in files.items():
        (tmp_path / name).write_text(json.dumps(value), encoding="utf-8")
    monkeypatch.setattr(report, "GATES", tmp_path)
    monkeypatch.setattr(report, "RUNS", tmp_path)
    page = report.page("x")
    assert "first alert came in week 2, when 10% of the messages were long and 87% of the decisions were still right" in page
    assert "6 rounds took 2 minutes on A GPU, and the new router is the mean of the released one and of the weights after the rounds 4, 5 and 6." in page
    assert "In week 3 it takes 85% right decisions, and the released router 47%" in page
    svg = report.chart(before, after)
    words = " ".join(e.text or "" for e in ET.fromstring(svg).iter("{http://www.w3.org/2000/svg}text"))
    assert "85% retrained router" in words and "47% released router" in words and words.count("alert") == 2 and words.count("ok") == 1
    low = report.chart([{**r, "right": 0.3} for r in before], after)
    assert ">0%</text>" in low and "40%" in low          # a value under 40% moves the bottom of the scale


# ---------------------------------------------------------------- release

@pytest.fixture
def runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Two small routers on disk, `old` is released and `new` passed the check."""
    for name in ("old", "new"):
        model = tmp_path / "runs" / name / "model"
        model.mkdir(parents=True)
        (model / "model.safetensors").write_bytes(name.encode())
        (model / CALIBRATION_FILE).write_text('{"alpha": 0.1}', encoding="utf-8")
        (model.parent / "train_summary.json").write_text(json.dumps({"train_sha256": "a" * 64, "long_sha256": "b" * 64}), encoding="utf-8")
    file = tmp_path / "release.json"
    monkeypatch.setattr(release, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(release, "GATES", tmp_path / "gate")
    monkeypatch.setattr(release, "read_release", lambda: read_release(file))
    monkeypatch.setattr(release, "write", lambda r, write=release.write: write(r, file))
    release.write({"run": "old", "model_id": model_id(tmp_path / "runs/old/model"), "previous": None})
    (tmp_path / "gate").mkdir()
    save_gate(tmp_path)
    return tmp_path


def save_gate(tmp_path: Path, passed: bool = True, against: str = "old") -> None:
    (tmp_path / "gate" / "new.json").write_text(json.dumps({
        "passed": passed, "report": "r.md", "released": {"run": against},
        "candidate": {"run": "new", "model_id": model_id(tmp_path / "runs/new/model")}}), encoding="utf-8")


def test_promote_and_rollback(runs: Path) -> None:
    new = release.promote("new")
    assert new["run"] == "new" and new["train_data"] == "a" * 12 and new["previous"]["run"] == "old"
    assert read_release(runs / "release.json") == new and b"\r" not in (runs / "release.json").read_bytes()
    with pytest.raises(SystemExit, match="already"):
        release.promote("new")
    assert release.rollback()["run"] == "old"
    with pytest.raises(SystemExit, match="no router before"):
        release.rollback()


def test_promote_refuses_what_was_not_checked(runs: Path) -> None:
    with pytest.raises(SystemExit, match="no result of the quality check"):
        release.promote("other")
    save_gate(runs, passed=False)
    with pytest.raises(SystemExit, match="did not pass"):
        release.promote("new")
    save_gate(runs, against="something-else")
    with pytest.raises(SystemExit, match="check it again"):
        release.promote("new")
    save_gate(runs)
    (runs / "runs/new/model" / CALIBRATION_FILE).write_text('{"alpha": 0.2}', encoding="utf-8")       # changed after the check
    with pytest.raises(SystemExit, match="not the ones that were checked"):
        release.promote("new")
    assert read_release(runs / "release.json")["run"] == "old"


def test_released_router_is_known() -> None:
    r = read_release()
    assert set(r) == {"run", "model_id", "train_data", "long_messages", "decision", "released", "previous"}
    assert (ROOT / r["decision"]).is_file() and (ROOT / "results" / "runs" / r["run"] / "train_summary.json").is_file()


def test_model_id_does_not_depend_on_line_endings(tmp_path: Path) -> None:
    (tmp_path / "model.safetensors").write_bytes(b"w")
    (tmp_path / CALIBRATION_FILE).write_bytes(b'{"b": 1,\n "a": 2}')
    first = model_id(tmp_path)
    (tmp_path / CALIBRATION_FILE).write_bytes(b'{"a": 2,\r\n "b": 1}')
    assert model_id(tmp_path) == first and len(first) == 12


# ---------------------------------------------------------------- MLflow and DVC

def test_every_training_goes_into_mlflow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    pytest.importorskip("mlflow", reason="needs: uv sync --extra cpu --group mlops")
    from mlflow import MlflowClient

    from mlops import track

    for name in ("router-x", "router-old"):
        run = tmp_path / "results" / "runs" / name
        (run / "model").mkdir(parents=True)
        (run / "model" / "model.safetensors").write_bytes(name.encode())
        (run / "model" / CALIBRATION_FILE).write_text("{}", encoding="utf-8")
        (run / "train_summary.json").write_text(json.dumps({"config": {"epochs": 2}, "best_epoch": 2, "train_sha256": "c" * 64,
                                                            "device": "cpu"}), encoding="utf-8")
        (run / "history.json").write_text(json.dumps([{"epoch": 1, "dev_loss": 0.9}, {"epoch": 2, "dev_loss": 0.5}]), encoding="utf-8")
    monkeypatch.setattr(track, "ROOT", tmp_path)
    monkeypatch.setattr(track, "RUNS", tmp_path / "results" / "runs")
    monkeypatch.setattr(track, "STORE", f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")
    monkeypatch.setattr(track, "read_release", lambda: {"run": "router-old", "previous": {"run": "router-x"}})
    assert track.main() == 0 and track.main() == 0          # the second time replaces, it does not add
    client = MlflowClient(track.STORE, track.STORE)
    found = client.search_runs([client.get_experiment_by_name("router").experiment_id])
    assert len(found) == 2 and found[0].data.params["train_sha256"] == "c" * 12
    assert [m.value for m in client.get_metric_history(found[0].info.run_id, "dev_loss")] == [0.9, 0.5]
    assert client.get_model_version_by_alias(track.MODEL, "released").tags["folder"] == "router-old"
    versions = {str(v.version): v.tags["folder"] for v in client.search_model_versions(f"name = '{track.MODEL}'")}
    assert versions == {"1": "router-x", "2": "router-old"}         # in the order of the releases, not of the alphabet


def test_dvc_steps_name_files_that_exist() -> None:
    import yaml

    stages = yaml.safe_load((ROOT / "dvc.yaml").read_text(encoding="utf-8"))["stages"]
    made = {next(iter(o)) if isinstance(o, dict) else o for s in stages.values() for o in (*s["outs"], *s.get("metrics", []))}
    for name, stage in stages.items():
        assert stage["cmd"].startswith("python -m ") and all(o[next(iter(o))]["cache"] is False for o in stage["outs"]), name
        for dep in stage["deps"]:
            assert dep in made or dep.startswith("results/runs/") or (ROOT / dep).exists(), dep
