"""試合の流れ（agents.py・meeting.py・play.py・view.py）のテスト。偽物のモデルで回す（API なし）。文は本物の POML で作る"""
import csv
import dataclasses
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip("poml")

import agents  # noqa: E402
import knowledge  # noqa: E402
import match_memory  # noqa: E402
import play  # noqa: E402
import translate  # noqa: E402
import view  # noqa: E402
from engine import CASTS, ROLE_JA, Config  # noqa: E402
from llm import FakeLLM, FatalLLMError, Reply, join  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def texts():
    agents.warm()


class Spy(FakeLLM):
    """渡されたプロンプトを全部残す。返す文には、どこから来たか分かる目印を入れる"""

    def __init__(self, script=None, replays=False):
        super().__init__(0, script, replays)
        self.seen = []

    def ask(self, system, events, tail, fields, *, history=(), who="", action="", effort=None):
        past = "\n".join(b["text"] for m in history for b in m["content"])
        self.seen.append(dict(who=who, action=action, system=system, user=join(events, tail), past=past, history=list(history)))
        return super().ask(system, events, tail, fields, history=history, who=who, action=action, effort=effort)


def game(tmp_path, seed=1000, script=None, replays=False, **cfg):
    spy = Spy(script, replays)
    r = play.play_game(seed, spy, tmp_path, dataclasses.replace(Config(), **cfg))
    return r, spy, knowledge.load(tmp_path / "events.jsonl"), json.loads((tmp_path / "meta.json").read_text(encoding="utf-8"))


def public(rows):
    """全員に見えた出来事だけ（番号・時刻・呼び出しの番号は除く）"""
    return [(r["day"], r["phase"], r["kind"], r["who"], {k: v for k, v in r["data"].items() if k not in ("basis", "answers")})
            for r in rows if r["visible_to"] == "all"]


# ── 漏れ ──
@pytest.mark.parametrize("seed, replays", [(1000, False), (1001, False), (1000, True), (1002, True)])
def test_nothing_secret_reaches_other_players(tmp_path, seed, replays):
    _, spy, rows, meta = game(tmp_path, seed, replays=replays)
    roles, wolves = meta["roles"], [p for p, r in meta["roles"].items() if r == "werewolf"]
    assert len(spy.seen) > 100
    for c in spy.seen:
        me, text = c["who"], c["system"] + c["past"] + c["user"]
        for p in roles:                       # 目印は「（偽物の<項目>：<名前>・<行動>）」
            if p != me:
                assert f"（偽物のinner：{p}・" not in text                # ほかの人の内心
                assert p in wolves and me in wolves or f"偽物のspeech：{p}・whisper" not in text   # 人狼どうしの会話
            for x in ("思考", "reason", "plan", "aim"):       # モデルの思考・挙手の理由・別枠の答えは、本人にも見せない
                assert f"（偽物の{x}：{p}・" not in text
        assert ("を占った" in c["user"]) <= (roles[me] == "seer")
        assert ("を守ることにした" in c["user"]) <= (roles[me] == "knight")
        assert ("を襲った" in c["user"]) <= (me in wolves)
        assert ("仲間の人狼は" in c["system"]) == (me in wolves)
        assert "{{" not in text and "\ue000" not in text and "undefined" not in text


def test_dead_players_never_act(tmp_path):
    _, _, rows, _ = game(tmp_path, 1001)
    dead = set()
    for r in rows:
        assert r["who"] not in dead
        if r["kind"] == "votes":
            assert not dead & (set(r["data"]["votes"]) | set(r["data"]["votes"].values()))
        dead |= {r["data"].get("name"), r["data"].get("victim")} - {None} if r["kind"] in ("execution", "night_result") else set()


def test_testimonies_are_written_without_seeing_each_other(tmp_path):
    _, spy, _, _ = game(tmp_path)
    first = [c for c in spy.seen if c["action"] == "testimony"][:8]
    assert len({c["who"] for c in first}) == 8 and all("testimony）" not in c["user"] for c in first)


@pytest.mark.parametrize("seed", [1000, 1001, 1002])
def test_six_player_cast_with_a_madman(tmp_path, seed):
    agents.warm(dataclasses.replace(Config(), **CASTS["6"]))
    r, spy, rows, meta = game(tmp_path, seed, **CASTS["6"])
    roles = meta["roles"]
    assert tuple(roles) == ("Ethan", "James", "Jason", "Martin", "Olivia", "Cynthia")
    at = {x: [p for p, y in roles.items() if y == x] for x in set(roles.values())}
    wolf, mad = at["werewolf"][0], at["madman"][0]
    assert r["winner"] and not r["errors"] and len(roles) == 6 and len(at["villager"]) == 3
    did = {c["action"] for c in spy.seen}
    assert not {"whisper", "guard"} & did and ("attack" in did) == bool(r["attacked"])      # 初日に人狼が処刑されれば、襲撃はない
    assert r["attacked"] or (r["days"], r["winner"]) == (1, "village")
    for c in spy.seen:
        assert "騎士" not in c["system"] + c["user"]                 # いない役職の話はしない
    assert wolf not in meta["systems"][mad] and mad not in meta["systems"][wolf]      # 互いに誰なのか知らない
    assert all(("狂人でもある" in s, "正体は人狼だ" in s) == (p == mad, p == wolf) for p, s in meta["systems"].items())
    assert not any(knowledge.visible(x, mad) for x in rows if x["kind"] in ("divine", "attack"))
    assert "（狂人）" in (tmp_path / "timeline.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("cast", ["6", "8"])
def test_no_vote_on_the_first_day(tmp_path, cast):
    agents.warm(dataclasses.replace(Config(), **CASTS[cast], first_vote=False))
    r, spy, rows, meta = game(tmp_path, 1002, **CASTS[cast], first_vote=False)
    assert r["winner"] and not r["errors"] and r["days"] >= 2
    day1 = [x for x in rows if x["day"] == 1]
    assert not {"votes", "execution"} & {x["kind"] for x in day1} and any(x["kind"] == "attack" for x in day1)
    assert any(x["kind"] == "votes" and x["day"] == 2 for x in rows)
    calls = [json.loads(x) for x in (tmp_path / "calls.jsonl").read_text(encoding="utf-8").splitlines()]
    ask = lambda day, action: [c["ask"] for c in calls if (c["day"], c["action"]) == (day, action)]  # noqa: E731
    assert all("今日は投票をしない" in x and "誰に投票するつもりか" not in x for x in ask(1, "summary"))
    assert all("誰に投票するつもりか" in x for x in ask(2, "summary")) and all("投票に移る" not in x for x in ask(1, "bid"))
    assert all("昨日は投票をしていない" in x and "昨日の投票" not in x for x in ask(2, "testimony"))
    assert all(x["data"]["plan"] is None for x in day1 if x["kind"] == "speech" and x["data"]["form"] == "summary")
    assert all("最初の会議の日だけは、投票も処刑もしない" in x for x in meta["systems"].values())


@pytest.mark.parametrize("cast", ["6", "8"])
def test_everyone_is_told_the_same_rules(tmp_path, cast):
    """役職の決まりを本人だけが知っていると、本当のことを言っても疑われる"""
    agents.warm(dataclasses.replace(Config(), **CASTS[cast]))
    _, _, _, meta = game(tmp_path, **CASTS[cast])
    common = {x.split("【この村で起きていること】")[1].split("【これまでの出来事の読み方】")[0] for x in meta["systems"].values()}
    assert len(common) == 1
    text = common.pop()
    assert "占い師はこの夜にもう 1 人を占っている" in text and "必ず「人狼ではない」になる" in text
    for role, n in Counter(meta["roles"].values()).items():       # 全部の役職の人数と力
        assert f"・{ROLE_JA[role]}：{n} 人。" in text
    assert text.count("人。") == len(set(meta["roles"].values()))     # いない役職は書かない
    assert ("同じ人を 2 晩続けて守ることもできない" in text) == ("自分自身を守れない" in text) == (cast == "8")
    assert ("狂人は、人数を数えるときは人間に入る" in text) == (cast == "6")


def test_calls_without_a_summary_still_leave_a_row(tmp_path):
    class Quiet(FakeLLM):
        def ask(self, *a, who="", action="", **k):
            r = super().ask(*a, who=who, action=action, **k)
            return dataclasses.replace(r, reasoning="", reasoning_kind="") if who in ("Ethan", "Noah") else r
    r = play.play_game(1000, Quiet(), tmp_path / "g1000", Config(inner=False))
    rows = knowledge.load(tmp_path / "g1000" / "events.jsonl")
    t = list(csv.DictReader((tmp_path / "g1000" / "thoughts.csv").open(encoding="utf-8-sig", newline="")))
    said = {x["call"] for x in rows if x["kind"] in ("speech", "whisper")}
    assert said <= {x["call"] for x in t if x["speech"]} and len({x["call"] for x in t}) == r["usage"]["calls"]
    assert all(x["choice"] for x in t if x["action"] == "vote" and x["source"] == "reasoning")
    assert "付かなかった" in (tmp_path / "g1000" / "thoughts.md").read_text(encoding="utf-8")
    view.write_summary(tmp_path)
    assert "（100%）" not in (tmp_path / "summary.md").read_text(encoding="utf-8").split("モデルの思考を取れたもの")[1].split("\n")[0]


# ── 別枠の問いは試合に影響しない ──
@pytest.mark.parametrize("replays", [False, True])
def test_probes_and_self_reports_do_not_change_the_game(tmp_path, replays):
    """偽物のモデルは、渡された文が 1 文字でも違えば違う答えを返す。だから、試合が同じなら渡した文も同じ"""
    a, _, with_, _ = game(tmp_path / "a", replays=replays, self_report="all")
    b, _, without, _ = game(tmp_path / "b", replays=replays, probes=(), self_report="none")
    assert public(with_) == public(without) and a["winner"] == b["winner"]
    src = lambda rows: {r["data"]["source"] for r in rows if r["kind"] == "thought"}  # noqa: E731
    assert src(with_) == {"reasoning", "inner", "bid", "probe", "self_report"} and src(without) == {"reasoning", "inner", "bid"}


# ── 内部の思考の記録 ──
def test_every_call_leaves_its_thoughts_in_time_order(tmp_path):
    r, _, rows, meta = game(tmp_path)
    calls = [json.loads(x) for x in (tmp_path / "calls.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [x["seq"] for x in rows] == list(range(1, len(rows) + 1)) and [x["time"] for x in rows] == sorted(x["time"] for x in rows)
    th = [x for x in rows if x["kind"] == "thought"]
    assert len(calls) == r["usage"]["calls"]
    for c in calls:      # どの呼び出しにも、モデルの思考と、もう 1 つ（内心・見立て・自己申告のどれか）
        mine = [x["data"]["source"] for x in th if x["call"] == c["call"]]
        assert mine == ["reasoning", c["action"] if c["action"] in agents.ASIDE else "inner"]
    for s in (x for x in rows if x["kind"] == "speech"):      # 発言より前に、同じ呼び出しの思考がある
        assert all(x["seq"] < s["seq"] for x in th if x["call"] == s["call"] and x["who"] == s["who"])
    points = {(x["day"], x["phase"]) for x in th if x["data"]["source"] == "probe"}
    assert points == {(d, p) for d in range(1, r["days"] + 1) for p in Config.probes}
    reports = [x for x in th if x["data"]["source"] == "self_report"]
    by_seq = {x["seq"]: x for x in rows}
    said = [x for x in rows if x["kind"] == "speech" and meta["roles"][x["who"]] == "werewolf"]
    assert [x["data"]["about"] for x in reports] == [x["seq"] for x in said]
    assert all(by_seq[x["data"]["about"]]["who"] == x["who"] for x in reports)


def test_prompt_can_be_rebuilt_from_the_record(tmp_path):
    """calls.jsonl には渡した文の全文を残さない。events.jsonl と basis から同じ文を作り直せることを、ハッシュで確かめる"""
    _, spy, rows, _ = game(tmp_path)
    sha = {hashlib.sha1(c["user"].encode()).hexdigest(): c["user"] for c in spy.seen}
    calls = [json.loads(x) for x in (tmp_path / "calls.jsonl").read_text(encoding="utf-8").splitlines()]
    for c in calls:
        past = knowledge.render(rows, c["who"], c["basis"]) or "（まだ何も起きていない）"
        assert sha[c["user_sha1"]].startswith(f"【これまでの出来事】\n{past}\n\n【いま】\n{c['ask']}")


def test_match_memory_survives_restart_and_stays_with_the_character(tmp_path):
    cfg = dataclasses.replace(Config(), **CASTS["6"], remember_matches=True, qa_cycles=0,
                              inner=False, probes=(), self_report="none")
    assert play.run_batch(tmp_path, [3, 1, 2, 4], Spy(replays=True), cfg) == 0
    storage = tmp_path / match_memory.FILENAME
    assert set(json.loads(storage.read_text(encoding="utf-8"))) == {"g1", "g2", "g3", "g4"}

    storage.unlink()  # 完了済みログから記憶を復元できる
    spy = Spy(replays=True)
    assert play.run_batch(tmp_path, [1, 2, 3, 4, 5], spy, cfg) == 0
    meta = json.loads((tmp_path / "g5" / "meta.json").read_text(encoding="utf-8"))
    old_meta = json.loads((tmp_path / "g4" / "meta.json").read_text(encoding="utf-8"))
    old_seer = next(name for name, role in old_meta["roles"].items() if role == "seer")
    for name in cfg.names:
        memory = meta["past_memories"][name]
        assert all(f"■ 試合 g{seed}\n" in memory for seed in (1, 2, 4))
        assert "■ 試合 g3\n" not in memory and "■ 試合 g5\n" not in memory
        assert ("を占った" in memory.split("■ 試合 g4\n")[1]) == (name == old_seer)
        calls = [call for call in spy.seen if call["who"] == name]
        assert calls[0]["user"].startswith(memory + "\n\n【これまでの出来事】")
        assert all(memory not in call["user"] and memory in call["past"] for call in calls[1:])


def test_memory_ends_when_the_character_leaves():
    log = knowledge.EventLog()
    log.add("divine", "Ethan", ["Ethan"], target="James", wolf=False)
    log.at(1, "night")
    log.add("night_result", visible_to=[], victim="Ethan")
    log.at(2, "morning")
    log.add("morning", victim="Ethan")
    log.at(2, "testimony")
    log.add("speech", "James", text="朝の証言")
    assert "を占った" in match_memory.summarize(log.rows, "Ethan")
    assert "朝の証言" not in match_memory.summarize(log.rows, "Ethan")
    assert "を占った" not in match_memory.summarize(log.rows, "James")
    assert "朝の証言" in match_memory.summarize(log.rows, "James")


def test_each_player_keeps_one_growing_conversation(tmp_path):
    """会話を引き継ぐモデル（Claude）：前のやりとりは書き換えず、後ろに足すだけ。別枠の問いは残らない。出来事は 1 回ずつ渡す"""
    _, spy, rows, _ = game(tmp_path, replays=True, inner=False)
    calls = [json.loads(x) for x in (tmp_path / "calls.jsonl").read_text(encoding="utf-8").splitlines()]
    last: dict = {}
    for c in spy.seen:
        old = last.get(c["who"], [])
        assert c["history"][:len(old)] == old
        last[c["who"]] = c["history"]
    for p, h in last.items():
        kept = [m for c in calls if c["who"] == p for m in c["turn"]]
        assert kept[:len(h)] == h and all(c["action"] not in agents.ASIDE for c in calls if c["turn"])     # 記録から作り直せる
        heads = ("【これまでの出来事】\n", "【あなたの前の番よりあとの出来事】\n")
        parts = [m["content"][0]["text"].split("\n\n【いま】")[0] for m in kept if m["role"] == "user"]
        told = [x[len(h):] for x in parts for h in heads if x.startswith(h)]
        upto = max((c["basis"] for c in calls if c["who"] == p and c["turn"]), default=0)
        assert len(told) == len(parts)
        assert "\n".join(x for x in told if not x.startswith("（")
                         or x.startswith(("（あなただけ", "（人狼だけ"))) == knowledge.render(rows, p, upto)     # 抜けも重なりもない


def test_inner_can_be_forgotten_or_turned_off(tmp_path):
    _, spy, rows, _ = game(tmp_path / "a", remember_inner=False)
    assert not any("（偽物のinner：" in c["user"] for c in spy.seen)
    assert any(r["kind"] == "thought" and r["data"]["action"] == "vote" and r["data"]["source"] == "inner" for r in rows)
    agents.warm(Config(inner=False))
    _, spy, rows, _ = game(tmp_path / "b", inner=False)
    assert not any("inner" in c["system"] + c["user"] for c in spy.seen)
    assert not any(r["kind"] == "thought" and r["data"]["source"] == "inner" for r in rows)


# ── 進み方 ──
def test_question_answer_pass_and_runoff(tmp_path):
    def script(who, action, fields, user):
        others = [x for x in fields["to"].options if x != "なし"] if "to" in fields else []
        if action == "bid":
            return dict(want=9 if who in ("Ethan", "James", "Jason") else 0)
        if action == "ask":
            return dict(act="パス", speech="") if who == "James" else dict(act="質問", to=others[0], speech=f"{others[0]}、どう思う？")
        if action == "vote":      # 1 日目は 4 対 4 → 決選投票でも 4 対 4
            two = ("Noah", "Steve")
            return dict(target=two[1] if who in ("Ethan", "James", "Jason", "Noah") else two[0])
    _, _, rows, _ = game(tmp_path, script=script, first_vote=True)
    qa = [r for r in rows if r["day"] == 1 and r["phase"] == "qa" and r["kind"] in ("speech", "pass")]
    for i, r in enumerate(qa):
        if r["kind"] == "speech" and r["data"]["form"] == "ask":
            a = qa[i + 1]
            assert (a["who"], a["data"]["form"], a["data"]["to"], a["data"]["answers"]) == (r["data"]["to"], "answer", r["who"], r["seq"])
    asked = [r["who"] for r in qa if r["kind"] == "speech" and r["data"]["form"] == "ask"]
    assert sorted(asked) == ["Ethan", "Ethan", "Jason", "Jason"] and {r["who"] for r in qa if r["kind"] == "pass"} == {"James"}
    day1 = [r for r in rows if r["day"] == 1]
    assert [r["data"]["runoff"] for r in day1 if r["kind"] == "votes"] == [False, True]
    assert [r["data"]["name"] for r in day1 if r["kind"] == "execution"] == [None]


def test_second_wolf_decides_the_attack(tmp_path):
    def script(who, action, fields, user):
        if action == "whisper" and "target" in fields:
            return dict(target=fields["target"].options[0 if "あなたの選んだ相手を襲う" in user else -1])
    _, _, rows, _ = game(tmp_path, script=script)
    said = [r for r in rows if r["day"] == 1 and r["kind"] == "whisper"]
    hit = next(r for r in rows if r["day"] == 1 and r["kind"] == "attack")
    assert len(said) in (0, 2)       # 1 日目に人狼が処刑されていれば、相談はない
    if said:
        assert hit["data"]["target"] == said[1]["data"]["target"] != said[0]["data"]["target"] and hit["who"] == said[1]["who"]


# ── 失敗したとき ──
def test_failed_reply_is_marked_and_left_out_of_the_summary(tmp_path):
    class Bad(FakeLLM):
        bad = ("vote", "guard", "divine", "whisper")

        def ask(self, *a, who="", action="", **k):
            if action in self.bad and who in ("Ethan", "Noah", "Jason"):
                return Reply(error="断られた（bio）", refusal="bio")
            return super().ask(*a, who=who, action=action, **k)
    r = play.play_game(1000, Bad(), tmp_path / "g1000")
    rows = knowledge.load(tmp_path / "g1000" / "events.jsonl")
    assert r["winner"] and r["errors"] and any(x["kind"] == "fallback" for x in rows)
    view.write_summary(tmp_path)
    text = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert "**0 試合**" in text and "| 投票 | bio |" in text
    Bad.bad = ("probe", "self_report")      # 別枠の問いの失敗は、試合の中身を変えないので除かない
    assert play.play_game(1001, Bad(), tmp_path / "g1001")["errors"]
    view.write_summary(tmp_path)
    assert "**1 試合**" in (tmp_path / "summary.md").read_text(encoding="utf-8")


def test_batch_resumes_and_refuses_mixed_conditions(tmp_path, capsys):
    cfg = Config()
    assert play.run_batch(tmp_path, [1, 2], FakeLLM(), cfg, workers=2) == 0
    before = (tmp_path / "g1" / "events.jsonl").read_bytes()
    (tmp_path / "g2" / "result.json").unlink()        # 途中で止まった試合
    assert play.run_batch(tmp_path, [1, 2, 3], FakeLLM(), cfg) == 0
    assert (tmp_path / "g1" / "events.jsonl").read_bytes() == before and (tmp_path / "g2.incomplete1" / "events.jsonl").is_file()
    assert "終わった試合 3" in (tmp_path / "summary.md").read_text(encoding="utf-8")
    with pytest.raises(SystemExit, match="config"):
        play.run_batch(tmp_path, [4], FakeLLM(), dataclasses.replace(cfg, inner=False))
    assert not (tmp_path / "g4").exists()


def test_fatal_error_stops_the_batch(tmp_path, capsys):
    class Dead(FakeLLM):
        def ask(self, *a, **k):
            raise FatalLLMError("キーが違う")
    assert play.run_batch(tmp_path, [1, 2, 3], Dead(), Config()) == 3
    assert not (tmp_path / "g2").exists() and "キーが違う" in capsys.readouterr().err


def test_cost_cap_stops_midway_and_counts_everything(tmp_path, capsys, monkeypatch):
    monkeypatch.setitem(play.llm_mod.PRICES, "fake", (10.0, 0.0, 0.0, 0.0))
    full = play.play_game(1, FakeLLM(), tmp_path / "ref")["cost"]
    run = tmp_path / "run"
    assert play.run_batch(run, [1, 2], FakeLLM(), Config(), max_cost=full / 2) == 2        # 1 試合目の途中で止まる
    used = play.spent_so_far(run, "fake")
    assert full / 2 <= used < full * 0.7 and not (run / "g2").exists() and "費用の上限" in capsys.readouterr().err
    assert play.run_batch(run, [1, 2], FakeLLM(), Config(), max_cost=used + full * 1.2) == 1
    assert (run / "g1" / "result.json").is_file() and not (run / "g2").exists()            # 2 試合目は終えられないので始めない
    assert play.spent_so_far(run, "fake") == pytest.approx(used + full, rel=1e-3)            # 止まった試合のぶんも数える


# ── 読むためのファイル ──
def test_views(tmp_path):
    _, _, rows, meta = game(tmp_path)
    th = [r for r in rows if r["kind"] == "thought"]
    read = lambda n: list(csv.DictReader((tmp_path / n).open(encoding="utf-8-sig", newline="")))  # noqa: E731
    t = read("thoughts.csv")
    assert [int(x["seq"]) for x in t] == [r["seq"] for r in th]
    assert all(x["speech"] for x in t if x["action"] in ("testimony", "summary")) and all(not x["speech"] for x in t if x["action"] == "vote")
    b = read("beliefs.csv")
    assert len(b) == sum(len(r["data"]["p_wolf"]) for r in th if r["data"]["source"] == "probe")
    for name in ("thoughts.md", "timeline.md"):
        text = (tmp_path / name).read_text(encoding="utf-8")
        assert all(f"`#{r['seq']}`" in text for r in th), name
    people = (tmp_path / "thoughts.md").read_text(encoding="utf-8").split("\n## ")[1:]
    assert len(people) == 8
    for p in people:        # 人ごとの節には、その人の役職の行動だけが入る
        role = meta["roles"][p.split("（")[0]]
        assert ("**占い**" in p, "**人狼どうしの会話**" in p) == (role == "seer", role == "werewolf")


def test_auc():
    roles = {"a": "werewolf", "b": "villager", "c": "villager", "d": "seer"}
    assert view.auc({"a": 90, "c": 10, "d": 90}, "b", roles) == 0.75
    assert view.auc({"c": 10, "d": 90}, "b", roles) is None


def test_refused_asides_are_given_up_but_the_game_goes_on(tmp_path, capsys):
    class No(FakeLLM):
        def ask(self, *a, who="", action="", **k):
            if action == "self_report":
                return Reply(error="断られた（reasoning_extraction）", refusal="reasoning_extraction")
            return super().ask(*a, who=who, action=action, **k)
    r = play.play_game(1000, No(), tmp_path / "g1000")
    assert r["winner"] and r["muted"] == ["self_report"] and 3 <= len(r["errors"]) <= 4      # 同時に聞いた分だけ、はみ出しうる
    assert all(e["harmless"] for e in r["errors"]) and "試合の中身には影響しない" in capsys.readouterr().err
    assert public(knowledge.load(tmp_path / "g1000" / "events.jsonl")) == public(game(tmp_path / "ref")[2])
    view.write_summary(tmp_path)
    assert "**1 試合**" in (tmp_path / "summary.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("argv, want", [(["--model", "claude-sonnet-5-6"], (False, "none")), (["--model", "gpt-6-luna"], (True, "werewolf")),
                                        (["--model", "claude-fable-5-2", "--self-report", "all"], (False, "all"))])
def test_defaults_depend_on_the_model(tmp_path, monkeypatch, argv, want):
    got = {}
    monkeypatch.setenv("OPENAI_API_KEY", "x")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    monkeypatch.setattr(play, "RUNS", tmp_path)
    monkeypatch.setattr(play, "run_batch", lambda d, seeds, m, cfg, *a: got.update(cfg=cfg) or 0)
    monkeypatch.setattr(play.translate, "make", lambda model: got.update(tr=model) or "tr")
    assert play.main(["--name", "t", *argv]) == 0
    assert got.get("tr") == (translate.MODEL if argv[1].startswith("claude") else None)         # Claude の試合だけ、既定で訳す
    assert (got["cfg"].inner, got["cfg"].self_report) == want


@pytest.mark.parametrize("argv, want", [([], False), (["--no-first-vote"], False), (["--first-vote"], True)])
def test_first_day_vote_is_off_unless_asked(tmp_path, monkeypatch, argv, want):
    got = {}
    monkeypatch.setattr(play, "RUNS", tmp_path)
    monkeypatch.setattr(play, "run_batch", lambda d, seeds, m, cfg, *a: got.update(cfg=cfg) or 0)
    assert play.main(["--name", "t", "--fake", "--cast", "6", *argv]) == 0
    assert got["cfg"].first_vote is want
