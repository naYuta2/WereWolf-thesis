"""試合の途中経過を画面に出す（play.py の --log）。

  talk  発言・投票・夜の出来事と、LLM を待った時間・ここまでの費用
  all   talk に加えて、内部の思考（モデルの思考・挙手の理由・見立て・自己申告・内心）も
  off   試合が終わったときの 1 行だけ

配役も出るので、試合に加わる人には見せない。出す文は timeline.md と同じ（view.py）。
"""
from __future__ import annotations

import sys
from typing import Optional

from engine import ROLE_JA
from knowledge import PHASE_JA
from view import ACTION_JA, event_md, thought_md

LEVELS = ("talk", "all", "off")


class Live:
    def __init__(self, level: str, roles: dict, label: str = ""):
        """label：何試合も同時に回すとき、行の頭に付ける試合の名前"""
        assert level in LEVELS, level
        self.level, self.roles, self.head = level, roles, None
        self.pre = f"{label} | " if label else ""

    def _print(self, text: str, end: str = "\n") -> None:
        try:
            sys.stdout.write("\n".join(self.pre + x for x in text.split("\n")) + end)
            sys.stdout.flush()
        except (OSError, ValueError):       # 出力先が閉じられた。試合は続ける（記録は別に残っている）
            self.level = "off"

    def _head(self, day: int, phase: str) -> None:
        if (day, phase) != self.head:
            self._print(f"\n── {day}日目・{PHASE_JA[phase]} ──")
            self.head = (day, phase)

    def event(self, r: dict) -> None:
        """記録に 1 件書かれるたびに呼ばれる"""
        if self.level == "off" or (r["kind"] == "thought" and self.level != "all"):
            return
        md = thought_md(r) if r["kind"] == "thought" else event_md(r)
        if md is None:
            return
        self._head(r["day"], r["phase"])
        who = f"{r['who']}（{ROLE_JA[self.roles[r['who']]]}）" if r["who"] else ""
        if r["kind"] == "speech":
            self._print(who + md.replace("**発言**", "", 1))
        else:
            self._print(f"{who} {md.replace('**', '')}".strip())

    def start(self, day: int, phase: str, action: str, names: list[str]) -> None:
        """LLM に聞き始めた"""
        if self.level != "off":
            self._head(day, phase)
        self.what = f"  … {ACTION_JA[action]}（{names[0] if len(names) == 1 else f'{len(names)} 人'}）を待っている"
        if self.level != "off" and not self.pre:       # 同時に何試合も回すときは、行が混ざらないように終わってから出す
            self._print(self.what, end="")

    def done(self, sec: float, cost: Optional[float]) -> None:
        if self.level != "off":
            tail = f" → {sec:.0f} 秒" + (f"・この試合 ${cost:.2f}" if cost is not None else "")
            self._print((self.what if self.pre else "") + tail)
