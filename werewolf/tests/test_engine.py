"""ルール（engine.py）と記録（knowledge.py）のテスト。LLM も POML も使わない"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import knowledge  # noqa: E402
from engine import CASTS, NAMES, Config, Game  # noqa: E402

ROLES = dict(zip(NAMES, ["werewolf", "werewolf", "seer", "knight", "villager", "villager", "villager", "villager"]))
ETHAN, JAMES, JASON, MARTIN, MICHAEL, NOAH, OLIVIA, STEVE = NAMES


def test_same_seed_same_cards_and_all_seats_get_every_role():
    a, b = Game(7), Game(7)
    assert a.roles == b.roles and a.order("testimony:1") == b.order("testimony:1") and a.first_divine() == b.first_divine()
    assert sorted(a.roles.values()) == sorted(Config().role_list())
    seen = {(p, r) for s in range(300) for p, r in Game(s).roles.items()}
    assert len(seen) == 8 * 4      # 名前と役職が結び付いていない


def test_first_divine_is_never_a_wolf_or_the_seer():
    for s in range(200):
        g = Game(s)
        t = g.first_divine()
        assert not g.is_wolf(t) and t != g.holder("seer")


def test_night():
    g = Game(0, roles=dict(ROLES))
    assert g.guard_targets() == [p for p in NAMES if p != MARTIN]
    assert g.resolve_night(NOAH, NOAH) is None and NOAH in g.alive           # 守られた
    assert NOAH not in g.guard_targets()                                     # 2 晩続けては守れない
    assert g.resolve_night(NOAH, STEVE) == NOAH and NOAH not in g.alive
    assert NOAH not in g.attack_targets() and not {ETHAN, JAMES} & set(g.attack_targets())
    assert g.divine(ETHAN) is True and ETHAN not in g.divine_targets()
    g.execute(JASON)
    assert g.holder("seer") is None and g.divine_targets() == []
    g.execute(MARTIN)
    assert g.guard_targets() == []


def test_votes_and_winner():
    assert Game.top({"a": "x", "b": "y", "c": "x"}) == ["x"]
    assert Game.top({"a": "x", "b": "y"}) == ["x", "y"]
    g = Game(0, roles=dict(ROLES))
    for p in (STEVE, OLIVIA, NOAH):
        assert g.winner() is None
        g.execute(p)
    assert g.winner() is None        # 人狼 2・人間 3
    g.execute(MICHAEL)
    assert g.winner() == "werewolf"  # 2 対 2
    g = Game(0, roles=dict(ROLES))
    g.execute(ETHAN)
    assert g.winner() is None
    g.execute(JAMES)
    assert g.winner() == "village"


def test_bad_casts_are_refused():
    for kw in (dict(werewolves=4), dict(werewolves=0), dict(seers=2), dict(names=("a", "a", "b", "c", "d"))):
        with pytest.raises(ValueError):
            Config(**kw).role_list()


def test_log_shows_each_row_only_to_those_who_may_see_it(tmp_path):
    log = knowledge.EventLog(tmp_path / "events.jsonl")
    log.add("divine", JASON, [JASON], target=ETHAN, wolf=True)
    log.add("whisper", ETHAN, [ETHAN, JAMES], text="Noah を狙おう")
    log.at(1, "testimony")
    log.add("thought", JASON, [JASON], source="inner", text="名乗るか迷う")
    log.add("thought", JASON, [], source="probe", text="秘密の見立て")
    log.add("speech", JASON, "all", form="testimony", text="おはよう")
    seer, wolf, other = (knowledge.render(log.rows, p) for p in (JASON, JAMES, STEVE))
    assert "Ethan は人狼だった" in seer and "名乗るか迷う" in seer and "狙おう" not in seer
    assert "狙おう" in wolf and "占った" not in wolf and "迷う" not in wolf
    assert other == "■ 1日目・会議・証言\nJason：おはよう"
    assert "秘密の見立て" not in seer + wolf + other
    assert [r["kind"] for r in knowledge.known(log.rows, JASON)] == ["divine", "speech"]       # 考えは「知っていた事実」に入れない
    assert [r["seq"] for r in knowledge.known(log.rows, JASON, upto=2)] == [1]
    assert knowledge.load(tmp_path / "events.jsonl") == log.rows


def test_lines_can_be_told_in_pieces():
    log = knowledge.EventLog()
    for day, phase, text in ((1, "testimony", "あ"), (1, "testimony", "い"), (1, "qa", "う"), (2, "testimony", "え")):
        log.at(day, phase)
        log.add("speech", JASON, "all", form="testimony", text=text)
        log.add("divine", JASON, [JASON], target=ETHAN, wolf=True)
    for me in (JASON, STEVE):
        whole = knowledge.lines(log.rows, me)
        for cut in range(9):
            assert knowledge.lines(log.rows, me, cut) + knowledge.lines(log.rows, me, since=cut) == whole
        assert "\n".join(whole) == knowledge.render(log.rows, me)


def test_status_and_pace_tell_only_what_everyone_knows():
    g = Game(0, Config(first_vote=True), roles=dict(ROLES))
    assert "8 → 7 → 6 → 5 → 4 人と減り、2 日目の夜に" in g.pace()
    assert g.status().splitlines()[1:] == ["処刑された人：まだいない", "夜に襲われて死んだ人：まだいない"]
    g.execute(ETHAN)
    g.resolve_night(JASON, None)
    s = g.status()
    assert "（6 人。このうち人狼は 1 人）" in s and "Ethan（人狼だった）" in s and "死んだ人：Jason" in s
    assert not any(x in s for x in ("占い師", "騎士", "村人"))        # 襲われた人の役職は知らされない
    five = Game(0, Config(names=NAMES[:5], werewolves=1, first_vote=True))
    assert "5 → 4 → 3 → 2 人と減り、2 日目の昼に" in five.pace()


def test_madman_counts_as_human_and_is_divined_as_not_a_wolf():
    cfg = Config(**CASTS["6"])
    assert sorted(cfg.role_list()) == ["madman", "seer", "villager", "villager", "villager", "werewolf"]
    g = Game(0, cfg, roles=dict(zip(cfg.names, cfg.role_list())))
    wolf, mad, seer, a, b, c = cfg.names
    assert g.divine(mad) is False and g.wolf_side(mad) and not g.is_wolf(mad) and g.wolves() == [wolf]
    assert mad in g.attack_targets() and g.mates(wolf) == [] and g.guard_targets() == []
    g.execute(a), g.resolve_night(b, None), g.execute(c)
    assert g.winner() is None               # 人狼 1・人間 2（狂人を含む）
    g.resolve_night(seer, None)
    assert g.winner() == "werewolf"         # 残りは人狼と狂人
    g = Game(0, cfg, roles=dict(zip(cfg.names, cfg.role_list())))
    g.execute(wolf)
    assert g.winner() == "village"          # 狂人が生きていても、人狼が全滅すれば人間の勝ち
    assert "狂人" not in Config().role_list() and Game(0, Config(**CASTS["8"])).roles == Game(0).roles


def test_no_first_vote_delays_the_end_by_a_day_but_not_the_number_of_misses():
    for cast, steps in (("6", "6 → 5 → 4 → 3 → 2 人と減り、3 日目の昼"), ("8", "8 → 7 → 6 → 5 → 4 人と減り、3 日目の昼")):
        g = Game(0, Config(**CASTS[cast]))        # 既定は、初日に投票しない
        assert steps in g.pace() and [g.votes_on(d) for d in range(3)] == [False, False, True]
    assert [Game(0, Config(first_vote=True)).votes_on(d) for d in range(3)] == [False, True, True]
