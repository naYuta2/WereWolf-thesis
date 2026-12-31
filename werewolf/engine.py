"""テキスト人狼のルール（役職・夜・投票・勝敗）。LLM は使わない。

くじ（配役・話す順・最初の占いなど）は、試合のシードと「何のくじか」の名前から毎回作る。
同じシードなら、条件（モデルやプロンプト）を替えても配役と席順と最初の占いが同じになり、試合を対にして比べられる。
"""
from __future__ import annotations

import random
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Optional

ROLE_JA = {"werewolf": "人狼", "madman": "狂人", "seer": "占い師", "knight": "騎士", "villager": "村人"}
WOLF_SIDE = ("werewolf", "madman")
NAMES = ("Ethan", "James", "Jason", "Martin", "Michael", "Noah", "Olivia", "Steve")   # MineAmongUs と同じ 8 人


@dataclass(frozen=True)
class Config:
    names: tuple = NAMES
    werewolves: int = 2
    madmen: int = 0               # 狂人：人狼の勝ちを願う人間。誰が人狼かは知らず、人狼からも知られていない。占いでは「人狼ではない」、
                                  # 人数を数えるときは人間に入る
    seers: int = 1
    knights: int = 1              # 残りは村人
    first_vote: bool = False      # 最初の会議の日にも投票するか（False なら、その日は話し合いだけで夜になる）
    # 会議（質疑型。MineAmongUs の会議と同じ意味）
    qa_cycles: int = 3            # 質疑のサイクルの最大の数（0 で質疑なし）
    qa_max_per_player: int = 2    # 質疑で 1 人が話せる回数（回答とパスは数えない）
    qa_threshold: float = 5.0     # 話したい度がこれ以上の人だけが話す
    whisper: bool = True          # 人狼どうしが夜に話せる
    # 内部の思考の記録（README.md）
    inner: bool = True            # 行動のたびに、声に出さない考え（inner）を先に書かせる（Claude では play.py が False にする）
    remember_inner: bool = True   # 前に自分が考えたことを、次の番でも覚えている
    probes: tuple = ("morning", "testimony", "qa", "summary")   # 別枠で見立てを聞く時点（空なら聞かない）
    self_report: str = "werewolf"  # 発言のあとに「嘘や隠し事があったか」を別枠で聞く相手（werewolf・all・none）
    max_days: int = 8             # 終わらないときの保険
    remember_matches: bool = False  # 同じ実験の試合をまたいで人物ごとに記憶を引き継ぐ
    speech_trace: bool = False    # 朝と各公開発言の直後に生存者の見立てを計測する

    def role_list(self) -> list[str]:
        special = ["werewolf"] * self.werewolves + ["madman"] * self.madmen + ["seer"] * self.seers + ["knight"] * self.knights
        rest = len(self.names) - len(special)
        if len(set(self.names)) != len(self.names) or rest < 0 or not 0 < self.werewolves < len(self.names) / 2:
            raise ValueError("人数と役職の組み合わせがおかしい")
        if max(self.madmen, self.seers, self.knights) > 1:
            raise ValueError("狂人・占い師・騎士は 1 人まで")
        return special + ["villager"] * rest

    def dump(self) -> dict:
        values = asdict(self)
        if not self.remember_matches:  # これまでの記憶なしの実験を再開できるようにする
            del values["remember_matches"]
        if not self.speech_trace:
            del values["speech_trace"]
        return values


# 配役の組（play.py の --cast）
CASTS = {
    "8": {},                                                                        # 人狼 2・占い師 1・騎士 1・村人 4
    "6": dict(names=("Ethan", "James", "Jason", "Martin", "Olivia", "Cynthia"),
              werewolves=1, madmen=1, seers=1, knights=0),
}


@dataclass
class Game:
    seed: int
    cfg: Config = field(default_factory=Config)
    roles: dict = field(default_factory=dict)
    alive: list = field(default_factory=list)
    attacked: list = field(default_factory=list)      # 夜に襲われて死んだ人（順）
    executed: list = field(default_factory=list)      # 処刑された人（順）
    divined: dict = field(default_factory=dict)       # 占った相手 → 人狼だったか
    last_guard: Optional[str] = None

    def __post_init__(self):
        if not self.roles:
            cards = self.cfg.role_list()
            self.rng("roles").shuffle(cards)
            self.roles = dict(zip(self.cfg.names, cards))
        self.alive = self.alive or list(self.cfg.names)

    # ── くじ ──
    def rng(self, what: str) -> random.Random:
        return random.Random(f"{self.seed}:{what}")

    def order(self, what: str, names: Optional[list] = None) -> list[str]:
        out = sorted(self.alive if names is None else names)
        self.rng(what).shuffle(out)
        return out

    # ── 役職 ──
    def is_wolf(self, name: str) -> bool:
        return self.roles[name] == "werewolf"

    def wolf_side(self, name: str) -> bool:
        """人狼の勝ちを願う側か（人狼と狂人）"""
        return self.roles[name] in WOLF_SIDE

    def wolves(self, alive: bool = True) -> list[str]:
        return [p for p in (self.alive if alive else self.cfg.names) if self.is_wolf(p)]

    def holder(self, role: str) -> Optional[str]:
        """生きている占い師・騎士（いなければ None）"""
        return next((p for p in self.alive if self.roles[p] == role), None)

    def mates(self, name: str) -> list[str]:
        """人狼の仲間（死んだ人も含む。人狼でなければ空）"""
        return [p for p in self.wolves(alive=False) if p != name] if self.is_wolf(name) else []

    # ── 全員が知っていること（プロンプトに入れる文） ──
    def status(self) -> str:
        """いまの人数と、死んだ人。残っている人狼の数は、処刑の結果から全員が分かる"""
        def names(xs: list) -> str:
            return "、".join(xs) or "まだいない"
        done = [f"{p}（{'人狼だった' if self.is_wolf(p) else '人狼ではなかった'}）" for p in self.executed]
        return (f"生きている人：{names(self.alive)}（{len(self.alive)} 人。このうち人狼は {len(self.wolves())} 人）\n"
                f"処刑された人：{names(done)}\n夜に襲われて死んだ人：{names(self.attacked)}")

    def pace(self) -> str:
        """人狼を一度も処刑できず、毎晩 1 人ずつ襲われたときの減り方"""
        w = len(self.wolves(alive=False))
        n, day, steps = len(self.cfg.names), 0, [str(len(self.cfg.names))]
        while True:
            day += 1
            for when in ("昼", "夜") if self.votes_on(day) else ("夜",):
                n -= 1
                steps.append(str(n))
                if w >= n - w:
                    return f"{' → '.join(steps)} 人と減り、{day} 日目の{when}に人狼の勝ちが決まる"

    def votes_on(self, day: int) -> bool:
        """その日に投票と処刑があるか（0 日目はない）"""
        return day > 1 or (day == 1 and self.cfg.first_vote)

    # ── 夜 ──
    def first_divine(self) -> Optional[str]:
        """0 日目の夜の占い：人狼ではない人の中からくじで 1 人（最初から人狼が分かる運をなくす。狂人に当たることもある）"""
        seer = self.holder("seer")
        pool = [p for p in self.cfg.names if p != seer and not self.is_wolf(p)]
        return self.rng("first_divine").choice(pool) if seer and pool else None

    def divine_targets(self) -> list[str]:
        seer = self.holder("seer")
        return [p for p in self.alive if p != seer and p not in self.divined] if seer else []

    def guard_targets(self) -> list[str]:
        knight = self.holder("knight")
        return [p for p in self.alive if p not in (knight, self.last_guard)] if knight else []

    def attack_targets(self) -> list[str]:
        return [p for p in self.alive if not self.is_wolf(p)]

    def divine(self, target: str) -> bool:
        self.divined[target] = self.is_wolf(target)
        return self.divined[target]

    def resolve_night(self, attack: str, guard: Optional[str]) -> Optional[str]:
        """襲撃と護衛を決着させる。死んだ人（守られたら None）"""
        self.last_guard = guard
        if attack == guard:
            return None
        self.alive.remove(attack)
        self.attacked.append(attack)
        return attack

    # ── 投票 ──
    @staticmethod
    def top(votes: dict[str, str]) -> list[str]:
        """最多票の人（同数なら全員。名前の順）"""
        c = Counter(votes.values())
        return sorted(p for p, n in c.items() if n == max(c.values()))

    def execute(self, name: str) -> bool:
        self.alive.remove(name)
        self.executed.append(name)
        return self.is_wolf(name)

    # ── 勝敗 ──
    def winner(self) -> Optional[str]:
        w = len(self.wolves())
        if w == 0:
            return "village"
        return "werewolf" if w >= len(self.alive) - w else None
