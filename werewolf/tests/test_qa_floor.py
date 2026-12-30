"""質疑で話す人の選び方（qa_floor.py）のテスト"""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import qa_floor  # noqa: E402


def B(want, to="", topic=""):
    return {"want": want, "to": to, "topic": topic}


def test_rank():
    r = random.Random(0)
    assert qa_floor.rank({"A": B(5), "B": B(9), "C": B(4), "D": B(None)}, {}, 5, 2, r) == ["B", "A"]
    assert qa_floor.rank({"A": B(7), "B": B(7)}, {"A": 1}, 5, 2, r) == ["B", "A"]      # 番の少ない人が先
    assert qa_floor.rank({"A": B(9), "B": B(6)}, {"A": 2}, 5, 2, r) == ["B"]           # 2 回話した人は出ない
    # 同じ相手・同じ種類は 2 人目から後ろに下げる（除かない）。種類が違えばそのまま
    bids = {"A": B(9, "X", "投票"), "B": B(8, "X", "投票"), "C": B(7, "X", "その他"), "D": B(6)}
    assert qa_floor.rank(bids, {}, 5, 2, r) == ["A", "C", "D", "B"]
