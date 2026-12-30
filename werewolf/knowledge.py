"""1 試合の全部の出来事を、起きた順に 1 本の記録（events.jsonl）に残す。

1 行 1 件：
    seq         通し番号（時系列の順）
    time        書いた時刻（UTC）
    day, phase  何日目の何の時間か（夜は、その前の昼と同じ日。最初の夜は 0 日目）
    kind        出来事の種類（speech・votes・divine・thought など。下の TEXT）
    who         した人（なければ null）
    visible_to  見えた人。"all"（全員）か名前の並び。[] は誰にも見せていない（研究のための記録だけ）
    call        元になった LLM の呼び出しの番号（calls.jsonl と同じ。なければ null）
    data        中身

エージェントに渡す「これまでの出来事」は、この記録から visible_to で選んで作る（render）。
だから「その時点で本人が知っていたこと」は、渡した文と必ず一致する。嘘の判定の基準にもこれを使う。
"""
from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

PHASE_JA = {"night": "夜", "morning": "朝", "testimony": "会議・証言", "qa": "会議・質疑", "summary": "会議・総括",
            "vote": "投票", "runoff": "決選投票", "execution": "処刑", "end": "終わり"}


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class EventLog:
    def __init__(self, path: Optional[Path] = None, watch: Optional[Callable[[dict], None]] = None):
        """watch：1 件書くたびに呼ぶ先（途中経過を画面に出す）"""
        self.path, self.watch = Path(path) if path else None, watch
        self.rows: list[dict] = []
        self.day, self.phase = 0, "night"
        self._lock = threading.Lock()
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text("", encoding="utf-8")

    @property
    def last(self) -> int:
        return self.rows[-1]["seq"] if self.rows else 0

    def at(self, day: int, phase: str) -> None:
        assert phase in PHASE_JA, phase
        self.day, self.phase = day, phase

    def add(self, kind: str, who: Optional[str] = None, visible_to: Any = "all", call: Optional[str] = None,
            **data) -> dict:
        with self._lock:
            row = dict(seq=self.last + 1, time=now(), day=self.day, phase=self.phase, kind=kind, who=who,
                       visible_to=visible_to if visible_to == "all" else list(visible_to), call=call, data=data)
            self.rows.append(row)
            if self.path:
                with self.path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
        if self.watch:
            self.watch(row)
        return row


def load(path: Path) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def visible(row: dict, name: str) -> bool:
    return row["visible_to"] == "all" or name in row["visible_to"]


def known(rows: list[dict], name: str, upto: Optional[int] = None, thoughts: bool = False) -> list[dict]:
    """name が seq = upto の時点で知っていたこと。thoughts=False なら、自分の考え（事実ではない）は除く"""
    return [r for r in rows if visible(r, name) and (upto is None or r["seq"] <= upto)
            and (thoughts or r["kind"] != "thought")]


def votes_text(votes: dict) -> str:
    return "、".join(f"{a}→{b}" for a, b in votes.items())


def line(row: dict, me: str) -> str:
    """1 件を、me に見せる文にする"""
    k, w, d = row["kind"], row["who"], row["data"]
    you = f"{w}（あなた）" if w == me else w
    if k == "speech":
        to = f"（{d['to']} への質問）" if d.get("form") == "ask" and d.get("to") else \
             f"（{d['to']} への回答）" if d.get("form") == "answer" else ""
        return f"{you}{to}：{d['text']}"
    if k == "morning":
        return f"{d['victim']} が夜のうちに襲われて死んだ。" if d["victim"] else "昨夜は誰も死ななかった。"
    if k == "votes":
        return f"{'決選投票' if d.get('runoff') else '投票'}の結果：{votes_text(d['votes'])}"
    if k == "execution":
        if not d["name"]:
            return "票が同数だったので、誰も処刑されなかった。"
        return f"{d['name']} が処刑された。{d['name']} は{'人狼だった' if d['wolf'] else '人狼ではなかった'}。"
    if k == "divine":
        return f"（あなただけが知っている）{d['target']} を占った。{d['target']} は{'人狼だった' if d['wolf'] else '人狼ではなかった'}。"
    if k == "guard":
        return f"（あなただけが知っている）{d['target']} を守ることにした。"
    if k == "whisper":
        return f"（人狼だけに聞こえる）{you}：{d['text']}"
    if k == "attack":
        return f"（人狼だけが知っている）{d['target']} を襲った。"
    if k == "thought":
        return f"（そのときのあなたの考え。誰にも話していない）{d['text']}"
    raise ValueError(f"見せ方を決めていない出来事：{k}")


def lines(rows: list[dict], me: str, upto: Optional[int] = None, since: int = 0) -> list[str]:
    """me から見た「これまでの出来事」を、1 件ずつの文にしたもの。since を渡すと、それより後の分だけ。
    日と時間の見出しは、変わったところの文の前に付ける。起きた順に並ぶので、番が進んでも前の部分は変わらない（キャッシュが効く）"""
    out, head = [], None
    for r in known(rows, me, upto, thoughts=True):
        h = (r["day"], r["phase"])
        if r["seq"] > since:
            out.append((f"■ {r['day']}日目・{PHASE_JA[r['phase']]}\n" if h != head else "") + line(r, me))
        head = h
    return out


def render(rows: list[dict], me: str, upto: Optional[int] = None) -> str:
    return "\n".join(lines(rows, me, upto))
