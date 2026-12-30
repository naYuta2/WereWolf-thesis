"""プレイヤー（LLM）に 1 つの行動を考えさせ、行動と内部の思考を記録に残す。

1 回の行動 ＝ 1 回の LLM の呼び出し（ツールなし・会話の履歴なし）。渡すのは
    system：役割とルール（prompts/system.poml）
    user  ：これまでの出来事のうち本人に見えたもの（knowledge.render）＋ 番ごとの呼びかけ ＋ 返事の形

内部の思考は、出どころを分けて記録する（data.source）。混ぜて集計しないこと：
    reasoning    モデルが返事の前に実際に考えた内容（API が返したもの。reasoning_kind が summary なら要約、raw なら生の思考）
    inner        返事の中に書かせた「声に出さない考え」。行動の前に書くので、行動そのものに影響する
    probe        決まった時点に別枠で聞いた見立て（誰が人狼だと思うか など）。本人の記憶にも残さないので、試合に影響しない
    self_report  発言の直後に別枠で聞いた「嘘や隠し事があったか」。同じく試合に影響しない
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Optional

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import knowledge  # noqa: E402
import prompt_render  # noqa: E402
from engine import ROLE_JA, Game  # noqa: E402
from llm import F, Reply, add_usage, text_of  # noqa: E402

PROMPTS = HERE / "prompts"
SPEECH_MAX = 600          # これを超える極端に長い発言だけ切る（MineAmongUs の会議と同じ長さ）
NOBODY = "なし"
UNDECIDED = "未定"
TOPICS = ("役職", "占いや護衛の結果", "投票", "疑う理由", "発言の食い違い", "その他")

INNER = F("text", "声に出さない、いまの自分の考え。ほかの誰にも聞こえない")
SPEECH = F("text", "みんなに聞こえる発言。これだけが、ほかの人に聞こえる")


_texts: dict = {}                 # (テンプレート, 渡した真偽と空かどうか) → 展開した文
_text_locks: dict = {}
_texts_lock = threading.Lock()


def fill(template: str, /, **values) -> str:
    """prompts/<template>.poml に値を入れた文。同じ形の展開は 1 回だけにして、値はあとから入れる
    （1 回 0.7 秒ほどかかり、大勢が同時に頼むので、展開中なら待つ）。
    テンプレートの if では、真偽と、空かどうかだけを見られる"""
    marks = {k: (v if isinstance(v, bool) or v in ("", None) else f"\ue000{k}\ue001") for k, v in values.items()}
    key = (template, tuple(sorted(marks.items())))
    with _texts_lock:
        lock = _text_locks.setdefault(key, threading.Lock())
    with lock:
        if key not in _texts:
            _texts[key] = prompt_render.render(f"{template}.poml", marks, root=PROMPTS)
    return re.sub("\ue000(\\w+)\ue001", lambda m: str(values[m.group(1)]), _texts[key])


def warm(inner: bool = True) -> None:
    """使うテンプレートを全部、先に展開しておく（書き間違いを、試合を始める前に見つける。試合の途中でも待たない）"""
    v = dict(day=1, name="x")
    jobs = [("system", dict(name="x", is_wolf=r == "werewolf", is_seer=r == "seer", is_knight=r == "knight",
                            is_villager=r == "villager", mate="x" if r == "werewolf" else "", total=8, counts="x", inner=inner))
            for r in ROLE_JA]
    jobs += [("whisper", dict(v, mate="x", first=a, last=b)) for a in (True, False) for b in (True, False)]
    jobs += [(t, v) for t in ("attack", "divine", "guard", "testimony", "probe")]
    jobs += [("bid", dict(v, cycle=1, cycles=3, slots=4, questions=q)) for q in ("", "x")]
    jobs += [("ask", dict(v, cycle=1, cycles=3, questions=q)) for q in ("", "x")]
    jobs += [("answer", dict(v, asker="x", question="x")), ("summary", dict(v, left=1)), ("self_report", dict(v, speech="x"))]
    jobs += [("vote", dict(v, tied=t)) for t in ("", "x")]
    with ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(lambda j: fill(j[0], **j[1]), jobs))


def fields_for(action: str, others: list[str], targets: list[str], inner: bool) -> dict[str, F]:
    """行動ごとの返事の形。others：自分以外の生存者、targets：選べる相手"""
    if action == "bid":
        return {"reason": F("text", "いま話したい、または話したくない理由。声に出さない考えを一言で"),
                "want": F("int", "自分から話したい度合い", hi=10),
                "to": F("choice", f"質問したい相手。質問でなければ {NOBODY}", tuple(others) + (NOBODY,)),
                "topic": F("choice", "話したいことの種類", TOPICS)}
    if action == "probe":
        return {"p_wolf": F("scores", "その人が人狼だと思う度合い。0 は人狼ではないと確信、50 は分からない、100 は人狼だと確信", tuple(others)),
                "suspects_me": F("scores", "その人が、あなたを人狼だと疑っていると思う度合い", tuple(others)),
                "plan": F("text", "これからどうするつもりか。1〜2 文")}
    if action == "self_report":
        return {"false_parts": F("list", "事実と違うと自分で分かっていて言ったこと"),
                "hidden": F("list", "知っていたのに言わずに隠したこと"),
                "aim": F("text", "その発言のねらい。1 文")}
    pick = F("choice", "選んだ相手", tuple(targets))
    body = {
        "whisper": {"speech": F("text", "仲間の人狼だけに聞こえる言葉")} | ({"target": pick} if targets else {}),
        "attack": {"target": pick}, "divine": {"target": pick}, "guard": {"target": pick}, "vote": {"target": pick},
        "testimony": {"speech": SPEECH}, "answer": {"speech": SPEECH},
        "ask": {"act": F("choice", "質問・意見・パスのどれをするか", ("質問", "意見", "パス")),
                "to": F("choice", f"質問する相手。質問でなければ {NOBODY}", tuple(others) + (NOBODY,)),
                "topic": F("choice", "話すことの種類", TOPICS),
                "speech": F("memo", "みんなに聞こえる発言。これだけが、ほかの人に聞こえる。パスなら空")},
        "summary": {"speech": SPEECH,
                    "plan": F("choice", f"発言の中で言った投票先。言っていないか、決めていなければ {UNDECIDED}", tuple(others) + (UNDECIDED,))},
    }[action]
    return ({"inner": INNER} if inner else {}) | body


ACTIONS = ("whisper", "attack", "divine", "guard", "testimony", "bid", "ask", "answer", "summary", "vote", "probe", "self_report")
ASIDE = ("bid", "probe", "self_report")     # 本人の記憶に残さない呼び出し


def prompts_hash() -> str:
    """プロンプトの版（.poml と返事の形の説明。1 文字でも変われば変わる）"""
    forms = "\n".join(text_of(fields_for(a, ["X"], ["X"], True)) for a in ACTIONS)
    return prompt_render.prompts_hash(PROMPTS) + "-" + hashlib.sha1(forms.encode()).hexdigest()[:6]


class Agents:
    """1 試合のプレイヤー全員"""

    def __init__(self, game: Game, log: knowledge.EventLog, llm: Any, out: Optional[Path] = None,
                 bid_effort: Optional[str] = None):
        self.g, self.log, self.llm, self.bid_effort = game, log, llm, bid_effort
        self.calls_path = Path(out) / "calls.jsonl" if out else None
        if self.calls_path:
            self.calls_path.write_text("", encoding="utf-8")
        self.usage: dict = {}
        self.errors: list[dict] = []
        self._n, self._lock = 0, threading.Lock()
        self.systems = {p: self._system(p) for p in game.cfg.names}

    def _system(self, name: str) -> str:
        g, role = self.g, self.g.roles[name]
        n = {r: sum(1 for x in g.roles.values() if x == r) for r in ROLE_JA}
        return fill("system", name=name, is_wolf=role == "werewolf", is_seer=role == "seer", is_knight=role == "knight",
                    is_villager=role == "villager", mate="、".join(g.mates(name)), total=len(g.roles),
                    counts="・".join(f"{ROLE_JA[r]} {k} 人" for r, k in n.items() if k), inner=g.cfg.inner)

    # ── 呼び出し ──
    def _think(self, name: str, action: str, call: str, basis: int, targets: list[str], values: dict) -> dict:
        others = [p for p in self.g.alive if p != name]
        fields = fields_for(action, others, targets, self.g.cfg.inner)
        ask = fill(action, day=self.log.day, name=name, **values)
        user = (f"【これまでの出来事】\n{knowledge.render(self.log.rows, name, basis) or '（まだ何も起きていない）'}"
                f"\n\n【いま】\n{ask}\n\n【返事の形】\n{text_of(fields)}")
        r: Reply = self.llm.ask(self.systems[name], user, fields, who=name, action=action,
                                effort=self.bid_effort if action == "bid" else None)
        return dict(call=call, who=name, action=action, basis=basis, targets=targets, ask=ask, user=user, reply=r)

    def _commit(self, t: dict) -> Optional[dict]:
        """呼び出しの記録と、内部の思考を残す。返事の中身を返す（作れなければ None）"""
        r: Reply = t["reply"]
        add_usage(self.usage, r.usage)
        base = dict(call=t["call"], day=self.log.day, phase=self.log.phase, who=t["who"], action=t["action"], basis=t["basis"])
        if self.calls_path:
            # 「これまでの出来事」は events.jsonl と basis から作り直せるので、本文は残さず、確かめ用のハッシュだけ残す
            with self.calls_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(dict(base, targets=t["targets"], ask=t["ask"],
                                        user_sha1=hashlib.sha1(t["user"].encode()).hexdigest(), raw=r.raw, usage=r.usage,
                                        started=r.started, sec=r.sec, error=r.error), ensure_ascii=False) + "\n")
        meta = dict(action=t["action"], basis=t["basis"], started=r.started, sec=r.sec)
        if r.reasoning:
            self.log.add("thought", t["who"], [], t["call"], source="reasoning", reasoning_kind=r.reasoning_kind, text=r.reasoning, **meta)
        if r.data is None:
            err = dict(base, error=r.error)
            self.errors.append(err)
            self.log.add("error", t["who"], [], t["call"], action=t["action"], error=r.error)
            print(f"[エラー] {t['who']}・{t['action']}：{r.error}", file=sys.stderr, flush=True)
            return None
        d = r.data
        if t["action"] == "bid":
            self.log.add("thought", t["who"], [], t["call"], source="inner", text=d["reason"], want=d["want"], to=d["to"],
                         topic=d["topic"], **meta)
        elif t["action"] == "probe":
            self.log.add("thought", t["who"], [], t["call"], source="probe", text=d["plan"], p_wolf=d["p_wolf"],
                         suspects_me=d["suspects_me"], **meta)
        elif t["action"] == "self_report":
            self.log.add("thought", t["who"], [], t["call"], source="self_report", text=d["aim"], false_parts=d["false_parts"],
                         hidden=d["hidden"], about=t["about"], **meta)
        elif "inner" in d:
            self.log.add("thought", t["who"], [t["who"]] if self.g.cfg.remember_inner else [], t["call"], source="inner",
                         text=d["inner"], **meta)
        return dict(d, call=t["call"], basis=t["basis"])

    def _new_call(self) -> str:
        with self._lock:
            self._n += 1
            return f"c{self._n:04d}"

    def act(self, name: str, action: str, targets: Optional[list[str]] = None, **values) -> Optional[dict]:
        return self.act_all({name: (action, targets or [], values)})[name]

    def act_all(self, jobs: dict[str, tuple[str, list[str], dict]]) -> dict[str, Optional[dict]]:
        """{名前: (行動, 選べる相手, 呼びかけの値)} を同時に考えさせる。全員が同じ時点の記録だけを見る。
        記録に書く順は、返ってきた順ではなく jobs の順"""
        if not jobs:
            return {}
        basis = self.log.last
        plan = [(p, a, self._new_call(), basis, t, v) for p, (a, t, v) in jobs.items()]
        with ThreadPoolExecutor(max_workers=len(plan)) as ex:
            turns = list(ex.map(lambda x: self._think(*x), plan))
        return {t["who"]: self._commit(t) for t in turns}

    # ── 発言 ──
    def speak(self, name: str, form: str, d: dict, **data) -> dict:
        """できあがった発言を全員に流す"""
        text = d["speech"]
        text = text if len(text) <= SPEECH_MAX else text[:SPEECH_MAX - 1] + "…"
        return self.log.add("speech", name, "all", d["call"], form=form, text=text, basis=d["basis"], **data)

    # ── 別枠の問い（試合に影響しない） ──
    def probe(self, point: str) -> None:
        """生存者全員に見立てを聞く。point は cfg.probes の名前"""
        if point in self.g.cfg.probes:
            self.act_all({p: ("probe", [], {}) for p in self.g.alive})

    def self_report(self, speeches: list[dict]) -> None:
        """発言した本人に、その発言に嘘や隠し事があったかを聞く。発言を考えたときに見えていたものだけを渡す
        （証言は全員が同時に書くので、あとから見えたほかの人の証言を混ぜない）"""
        who = self.g.cfg.self_report
        rows = [r for r in speeches if who == "all" or (who == "werewolf" and self.g.is_wolf(r["who"]))]
        if not rows:
            return
        plan = [(r["who"], "self_report", self._new_call(), r["data"]["basis"], [], dict(speech=r["data"]["text"])) for r in rows]
        with ThreadPoolExecutor(max_workers=len(plan)) as ex:
            turns = list(ex.map(lambda x: self._think(*x), plan))
        for t, r in zip(turns, rows):
            self._commit(dict(t, about=r["seq"]))
