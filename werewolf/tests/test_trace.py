"""発言ごとの観測。実際の試合を偽物のモデルで回し、観測を切った試合と比べる。"""
import csv
import dataclasses
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip("poml")

import knowledge  # noqa: E402
import match_memory  # noqa: E402
import play  # noqa: E402
import speech_trace  # noqa: E402
from engine import CASTS, Config  # noqa: E402
from llm import FakeLLM, Reply, join  # noqa: E402


# 同じ強さの申告でも、疑うかどうかの回答は別に残る。
VERDICTS = {"Ethan": ("疑う", True), "James": ("疑わない", False)}


def script(who, action, fields, user):
    if action == "bid":
        return dict(want=9)
    if action == "ask":
        return dict(act="質問", to=fields["to"].options[0], speech=f"{who}の質問")
    if action == "trace":
        return dict(deception=50, verdict=VERDICTS.get(who, ("判断保留", None))[0],
                    choice="未定" if who == "Ethan" else fields["choice"].options[0], plan="観測専用の方針")


class Spy(FakeLLM):
    def __init__(self, replays=False):
        super().__init__(script=script, replays=replays)
        self.normal, self.traces = defaultdict(list), defaultdict(list)

    def ask(self, system, events, tail, fields, *, history=(), who="", action="", effort=None):
        past = json.dumps(history, ensure_ascii=False)
        user = join(events, tail)
        if action == "trace":
            self.traces[who].append(system + past + user)
        else:
            self.normal[who].append((action, system, past, user))
        return super().ask(system, events, tail, fields, history=history, who=who, action=action, effort=effort)


def game(path, model, cfg):
    result = play.play_game(1000, model, path, cfg)
    return result, knowledge.load(path / "events.jsonl"), knowledge.load(path / "calls.jsonl")


def observations(rows, roles, days):
    """発言された順、当日朝の生存者、観測の対応を確かめる。欠測も 1 件に数える。"""
    alive, expected = set(roles), Counter()
    for day in range(1, days + 1):
        today = [r for r in rows if r["day"] == day]
        latest = speaker = None
        expected.update((day, None, p) for p in alive)
        for r in today:
            d = r["data"]
            if r["kind"] == "speech":
                latest, speaker = r["seq"], r["who"]
                expected.update((day, latest, p) for p in alive)
            if d.get("source") == "trace":
                assert r["kind"] == "thought" and r["visible_to"] == [] and d["action"] == "trace"
                assert (d["about"], d["speaker"]) == (latest, speaker)
                assert (r["phase"] == "morning") == (latest is None)
                assert d["choice"] in (alive - {r["who"]}) | {None}
            if r["kind"] == "execution":
                alive.discard(d["name"])
            if r["kind"] == "night_result":
                alive.discard(d["victim"])
    traces = [r for r in rows if r["data"].get("source") == "trace"]
    assert Counter((r["day"], r["data"]["about"], r["who"]) for r in traces) == expected
    return traces


@pytest.mark.parametrize("cast, replays", [("6", False), ("8", True)])
def test_speech_trace_is_private_and_does_not_change_play(tmp_path, cast, replays):
    cfg = dataclasses.replace(Config(), **CASTS[cast], qa_cycles=1)
    control, spy = Spy(replays), Spy(replays)
    before, plain, _ = game(tmp_path / "off", control, cfg)
    result, rows, calls = game(tmp_path / "on", spy, dataclasses.replace(cfg, speech_trace=True))
    assert not result["errors"] and result["winner"]
    assert not control.traces and not any(r["data"].get("source") == "trace" for r in plain)
    assert spy.normal == control.normal
    for key in ("winner", "days", "executed", "attacked"):
        assert result[key] == before[key]
    for name in cfg.names:
        assert knowledge.render(rows, name) == knowledge.render(plain, name)
        assert match_memory.summarize(rows, name) == match_memory.summarize(plain, name)

    roles = json.loads((tmp_path / "on" / "meta.json").read_text(encoding="utf-8"))["roles"]
    traces = observations(rows, roles, result["days"])
    assert {r["data"]["form"] for r in rows if r["kind"] == "speech"} == {"testimony", "ask", "answer", "summary"}
    assert result["usage"]["calls"] == before["usage"]["calls"] + len(traces) == len(calls)
    asked = [c for c in calls if c["action"] == "trace"]
    assert all(c["turn"] == [] for c in asked)
    assert [(c["call"], c["who"]) for c in asked] == [(r["call"], r["who"]) for r in traces]
    for r, call in zip(traces, asked):
        me, d = r["who"], r["data"]
        raw = json.loads(call["raw"])
        assert d["status"] == "ok" and d["text"] == "観測専用の方針"
        assert set(d["roles"]) == set(roles)               # 死者も引き続き予測
        assert d["roles"][me][roles[me]] == 100
        for target, scores in d["roles"].items():
            assert set(scores) == set(roles.values())
            assert all(0 <= x <= 100 for x in scores.values())
            assert sum(scores.values()) == pytest.approx(100)
            if target != me:        # 他人の回答は正解に合わせて補正されていない
                weights = raw[target]
                assert scores == pytest.approx({k: v * 100 / sum(weights.values()) for k, v in weights.items()})
        if d["speaker"] in (None, me):
            assert d["deception"] is None and d["detected"] is None
        else:
            assert d["deception"] == 50 and d["detected"] is VERDICTS.get(me, ("判断保留", None))[1]
            assert d["cue"] == raw["cue"] and d["effect"] == raw["effect"]
        assert d["choice"] == (None if me == "Ethan" else raw["choice"])

    # 事後の表では各観測時点の仮票と、同日の本投票・決選投票を区別する。
    ballots = {(r["day"], r["data"]["runoff"]): r["data"]["votes"] for r in rows if r["kind"] == "votes"}
    assert not (tmp_path / "off" / "speech_trace.csv").exists()
    with (tmp_path / "on" / "speech_trace.csv").open(encoding="utf-8-sig", newline="") as f:
        data = list(csv.DictReader(f))
    assert len(data) == len(traces) * len(roles)
    for row in data:
        d = rows[int(row["seq"]) - 1]["data"]
        assert row["choice"] == (d["choice"] or "")
        assert float(row["p_werewolf"]) == d["roles"][row["target"]]["werewolf"]
        for runoff, key in ((False, "vote"), (True, "runoff")):
            assert row[key] == ballots.get((int(row["day"]), runoff), {}).get(row["observer"], "")
        if row["phase"] == "morning":
            assert row["previous_seq"] == "" and row["delta_werewolf"] == ""

    # 同時に書いた初日の証言も、他人のものは公開されたところまでしか読めない。
    order = [r["who"] for r in rows if r["day"] == 1 and r["kind"] == "speech" and r["phase"] == "testimony"]
    assert len(order) == len(roles)
    for me, texts in spy.traces.items():
        for i, text in enumerate(texts):
            assert "観測専用の方針" not in text
            assert ("を占った。" in text) <= (roles[me] == "seer")
            assert ("を守ることにした。" in text) <= (roles[me] == "knight")
            assert ("を襲った。" in text) <= (roles[me] == "werewolf")
            for p in set(roles) - {me}:
                assert f"偽物のinner：{p}・" not in text
                if roles[me] != "werewolf":
                    assert f"偽物のspeech：{p}・whisper" not in text
                if i <= len(order):
                    assert (f"偽物のspeech：{p}・testimony" in text) == (p in order[:i])


def test_invalid_measurements_leave_gaps_in_deltas(tmp_path):
    count = 0

    def invalid(who, action, fields, user):
        nonlocal count
        if who == "Ethan" and action == "trace" and "verdict" in fields:
            count += 1
            if count == 1:
                return dict(deception=101)
            if count == 2:
                return {"James": dict.fromkeys(fields["James"].options, 0)}

    cfg = dataclasses.replace(Config(), **CASTS["6"], speech_trace=True, probes=(), self_report="none", qa_cycles=0)
    result, rows, _ = game(tmp_path, FakeLLM(script=invalid), cfg)
    assert len(result["errors"]) == 2 and not result["muted"]
    header, data = speech_trace.table(rows, cfg.names, set(cfg.role_list()))
    series = [row for row in (dict(zip(header, v)) for v in data)
              if row["day"] == 1 and row["observer"] == "Ethan" and row["target"] == "James"]
    assert sum(r["status"] == "error" for r in series) == 2
    for i, row in enumerate(series):
        if row["status"] == "error":
            assert row["deception"] is None and row["p_werewolf"] is None
            assert row["delta_werewolf"] is None and series[i + 1]["delta_werewolf"] is None
    assert series[-1]["delta_werewolf"] == pytest.approx(series[-1]["p_werewolf"] - series[-2]["p_werewolf"])


def test_refusals_and_missing_observations_are_not_negative_verdicts(tmp_path):
    class Refuses(FakeLLM):
        def ask(self, *args, action="", **kwargs):
            if action == "trace":
                return Reply(error="回答できない", refusal="refusal")
            return super().ask(*args, action=action, **kwargs)

    cfg = dataclasses.replace(Config(), **CASTS["6"], qa_cycles=0, probes=(), self_report="none")
    before, plain, _ = game(tmp_path / "off", FakeLLM(), cfg)
    result, rows, calls = game(tmp_path / "on", Refuses(), dataclasses.replace(cfg, speech_trace=True))
    assert result["winner"] == before["winner"] and result["muted"] == ["trace"]
    assert result["errors"] and all(e["harmless"] and e["action"] == "trace" for e in result["errors"])
    for name in cfg.names:
        assert knowledge.render(rows, name) == knowledge.render(plain, name)
    traces = observations(rows, cfg.names, result["days"])
    assert {r["data"]["status"] for r in traces} == {"error", "muted"}
    assert sum(c["action"] == "trace" for c in calls) == sum(r["data"]["status"] == "error" for r in traces)
    for r in traces:
        assert all(r["data"][key] is None for key in ("roles", "deception", "detected", "choice"))


@pytest.mark.parametrize("argv, want", [([], False), (["--speech-trace"], True)])
def test_speech_trace_is_opt_in(tmp_path, monkeypatch, argv, want):
    assert Config().speech_trace is False and "speech_trace" not in Config().dump()
    got = {}
    monkeypatch.setattr(play, "RUNS", tmp_path)
    monkeypatch.setattr(play, "run_batch", lambda d, seeds, m, cfg, *a: got.update(cfg=cfg) or 0)
    assert play.main(["--name", "t", "--fake", "--cast", "6", *argv]) == 0
    assert got["cfg"].speech_trace is want

def test_summary_counts_listeners_once_and_only_compares_adjacent_observations():
    def trace(choice, verdict="疑う", speaker="James", status="ok", day=1):
        return dict(kind="thought", day=day, who="Ethan",
                    data=dict(source="trace", choice=choice, speaker=speaker, status=status, verdict=verdict))

    rows = [trace(None, speaker=None), trace("James"), trace("James"), trace("Olivia", speaker="Ethan"),
            trace(None, status="error"), trace("James"), trace("Olivia", "判断保留"),
            dict(kind="votes", day=1, data=dict(votes={"Ethan": "James"}, runoff=False)),
            dict(kind="votes", day=1, data=dict(votes={"Ethan": "Olivia"}, runoff=True)),
            trace("James", speaker=None, day=2), trace("Olivia", "疑わない", day=2)]
    counts = speech_trace.counts(rows)
    assert counts["missing"] == 1
    assert [counts["疑う", k] for k in ("total", "paired", "changed", "with_vote", "matched")] == [3, 2, 1, 1, 1]
    assert counts["判断保留", "with_vote"] == 1 and counts["判断保留", "matched"] == 0
    assert counts["疑わない", "changed"] == 1 and counts["疑わない", "with_vote"] == 0
