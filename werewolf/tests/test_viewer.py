"""ビュアーのデータ（viewer.py）と、思考の日本語訳（translate.py）のテスト。偽物のモデルで回す（API なし）"""
import csv
import dataclasses
import json
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip("poml")

import agents  # noqa: E402
import knowledge  # noqa: E402
import play  # noqa: E402
import translate  # noqa: E402
import viewer  # noqa: E402
from engine import CASTS, Config  # noqa: E402
from llm import FakeLLM, Reply  # noqa: E402

SIX = dataclasses.replace(Config(), **CASTS["6"], inner=False)


@pytest.fixture(scope="module", autouse=True)
def texts():
    agents.warm(SIX)


def read_js(path: Path):
    """WOLF.index(...)・WOLF.log(id, ...) の中身"""
    m = re.fullmatch(r"WOLF\.(index|log)\((.*)\)\n", path.read_text(encoding="utf-8"), re.S)
    args = json.loads(f"[{m.group(2)}]")
    return args[0] if m.group(1) == "index" else args


class English(FakeLLM):
    def ask(self, *a, **k):
        r = super().ask(*a, **k)
        return dataclasses.replace(r, reasoning="I'm the wolf.\n\nI'll stay quiet.", reasoning_kind="summary")


def test_running_game_can_be_followed_and_ends_as_done(tmp_path):
    d, seen = tmp_path / "runs" / "try" / "g1000", []

    class Peek(FakeLLM):
        def ask(self, *a, who="", action="", **k):
            if who == "Ethan":
                i, x = read_js(d / "log.js")
                seen.append((i, x["state"], x["waiting"]["action"], len(x["rows"]), read_js(tmp_path / "runs" / "index.js")[0]["state"]))
                assert action == x["waiting"]["action"] and "Ethan" in x["waiting"]["names"]
            return super().ask(*a, who=who, action=action, **k)
    r = play.play_game(1000, Peek(), d, SIX)
    assert {(i, s, t) for i, s, _, _, t in seen} == {("try/g1000", "running", "running")}
    assert [n for *_, n, _ in seen] == sorted(n for *_, n, _ in seen) and seen[-1][3] > 50
    i, x = read_js(d / "log.js")
    rows = knowledge.load(d / "events.jsonl")
    assert (x["state"], x["winner"], x["days"], x["waiting"]) == ("done", r["winner"], r["days"], None)
    assert [(q["seq"], q["kind"], q["who"]) for q in x["rows"]] == [(q["seq"], q["kind"], q["who"]) for q in rows]
    g = read_js(tmp_path / "runs" / "index.js")[0]
    assert (g["id"], g["state"], g["players"], g["first_vote"], g["cast"]["madman"]) == ("try/g1000", "done", 6, False, 1)


def test_old_stopped_and_broken_games(tmp_path, capsys):
    runs = tmp_path / "runs"
    for s in (1, 2, 3):
        play.play_game(s, FakeLLM(), runs / "a" / f"g{s}", SIX)
    (runs / "a" / "g2" / "result.json").unlink()                     # 途中で止まった試合
    meta = json.loads((runs / "a" / "g1" / "meta.json").read_text(encoding="utf-8"))
    del meta["config"]["first_vote"]                                  # この設定ができる前の試合は、初日も投票していた
    (runs / "a" / "g1" / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    (runs / "a" / "g3" / "meta.json").write_text("{", encoding="utf-8")
    for p in runs.glob("a/*/log.js"):
        p.unlink()
    assert viewer.main([str(runs)]) == 0
    got = {g["game"]: g for g in read_js(runs / "index.js")}
    assert set(got) == {"g1", "g2"} and "g3" in capsys.readouterr().err
    assert got["g1"]["first_vote"] is True and (got["g2"]["state"], got["g2"]["winner"]) == ("stopped", None)


def test_viewer_files_never_stop_a_game(tmp_path, monkeypatch):
    monkeypatch.setattr(viewer.os, "replace", lambda *a: (_ for _ in ()).throw(PermissionError()))
    assert play.play_game(1000, FakeLLM(), tmp_path / "runs" / "a" / "g1000", SIX)["winner"]
    assert not list(tmp_path.rglob("*.tmp")) and not list(tmp_path.rglob("log.js"))


def test_viewer_page_needs_nothing_from_outside():
    html = (viewer.HERE / "viewer.html").read_text(encoding="utf-8")
    assert set(re.findall(r"https?://[^\s\"'<>)]+", html)) == {"http://www.w3.org/2000/svg"}
    assert {k for k in knowledge.PHASE_JA} == set(re.findall(r"(\w+): ", re.search(r"const PHASE = \{(.*?)\}", html).group(1)))


# ── 日本語訳 ──
def test_translation_is_added_next_to_the_original(tmp_path):
    d = tmp_path / "runs" / "a" / "g1000"
    play.play_game(1000, English(), d, SIX)
    before, tr = (d / "events.jsonl").read_bytes(), FakeLLM()
    calls = []
    tr.script = lambda who, action, fields, user: calls.append(user) or {k: f"私は人狼だ（{k}）。\n\n黙っていよう。" for k in fields}
    ja = translate.game(d, tr)
    want = [r["seq"] for r in knowledge.load(d / "events.jsonl") if r["kind"] == "thought" and r["data"]["source"] == "reasoning"]
    assert [int(k) for k in ja["text"]] == want and len(calls) == -(-len(want) // translate.BATCH) and "I'm the wolf." in calls[0]
    assert ja["text"][str(want[0])] == f"私は人狼だ（t{want[0]}）。\n\n黙っていよう。"          # 番号の取り違えがなく、段落も残る
    assert (d / "events.jsonl").read_bytes() == before
    rows = {q["seq"]: q for q in read_js(d / "log.js")[1]["rows"]}
    assert all(rows[s]["data"]["ja"].startswith("私は人狼だ") and rows[s]["data"]["text"].startswith("I'm") for s in want)
    t = list(csv.DictReader((d / "thoughts.csv").open(encoding="utf-8-sig", newline="")))
    assert all(bool(x["text_ja"]) == (x["source"] == "reasoning") for x in t)
    assert "> 原文：\n> I'm the wolf." in (d / "thoughts.md").read_text(encoding="utf-8")
    calls.clear()
    assert translate.game(d, tr)["text"] == ja["text"] and not calls          # 訳したものは、もう訳さない


def test_failed_parts_keep_the_original_and_are_tried_next_time(tmp_path, capsys):
    d = tmp_path / "runs" / "a" / "g1000"
    play.play_game(1000, English(), d, SIX)

    class Half(FakeLLM):
        n = 0

        def ask(self, *a, **k):
            Half.n += 1
            return Reply(error="断られた", refusal="x") if Half.n == 1 else super().ask(*a, **k)
    ja = translate.game(d, Half())
    assert ja["failed"] == translate.BATCH and "訳せなかった思考 10 件" in capsys.readouterr().err
    assert len(translate.game(d, FakeLLM())["text"]) == len(ja["text"]) + translate.BATCH


def test_japanese_thoughts_are_left_alone(tmp_path):
    assert translate.english("I'll say 「正直、怖いよ」 and keep my speech short, asking Jason why he waited.")
    assert not translate.english("James は人狼だと思う。") and not translate.english("")
    d = tmp_path / "runs" / "a" / "g1000"
    play.play_game(1000, FakeLLM(), d, SIX)          # 偽物の思考は日本語
    assert translate.game(d, None)["text"] == {} and not (d / "ja.json").exists()


def test_batch_translates_after_each_game_and_counts_the_cost(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(play.llm_mod.PRICES, "fake", (10.0, 0.0, 0.0, 0.0))
    run = tmp_path / "runs" / "a"
    assert play.run_batch(run, [1], English(), SIX, translator=FakeLLM()) == 0
    game = json.loads((run / "g1" / "result.json").read_text(encoding="utf-8"))["cost"]
    ja = translate.read(run / "g1")["cost"]
    assert ja > 0 and play.spent_so_far(run, "fake") == pytest.approx(game + ja, rel=1e-3) and "＋ 訳 $" in capsys.readouterr().out
