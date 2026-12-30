"""質疑で話す人の選び方。MineAmongUs の研究コードの brain/qa_floor.py から、使う部分だけを移した。"""
from __future__ import annotations

from typing import Any

PASS_LIMIT = 2      # この人数が続けてパスしたら、挙手の内容が古くなったとみなしてサイクルを終える


def rank(bids: dict[str, dict], turns: dict[str, int], threshold: float, max_turns: int, rng: Any) -> list[str]:
    """話す順。話したい度の高い順、同じなら質疑で話した回数の少ない人が先、それも同じならくじ。
    相手と種類が両方同じ質問をしたい人が複数いれば、2 人目からは後ろに下げる（除きはしない）"""
    ok = [p for p, b in bids.items() if b.get("want") is not None and b["want"] >= threshold
          and turns.get(p, 0) < max_turns]
    ok.sort(key=lambda p: (-bids[p]["want"], turns.get(p, 0), rng.random()))
    first, later, seen = [], [], set()
    for p in ok:
        key = (bids[p].get("to"), bids[p].get("topic"))
        if key[0] and key[1] and key in seen:
            later.append(p)
        else:
            seen.add(key)
            first.append(p)
    return first + later


def questions_text(qs: list[dict]) -> str:
    """これまでの質問と、答えが出たかの一覧"""
    out = []
    for q in qs:
        t = q["text"] if len(q["text"]) <= 60 else q["text"][:59] + "…"
        out.append(f"・{q['who']} → {q['to']}（{q['topic']}）「{t}」："
                   + ("回答あり" if q.get("answered") else "まだ回答なし"))
    return "\n".join(out)
