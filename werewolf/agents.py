"""プレイヤー（LLM）に 1 つの行動を考えさせ、行動と内部の思考を記録に残す。

1 回の行動 ＝ 1 回の LLM の呼び出し（ツールなし）。渡すのは
    system：役割とルール（prompts/system.poml）
    user  ：これまでの出来事のうち本人に見えたもの（knowledge.lines）＋ 番ごとの呼びかけ ＋ 返事の形

Claude（llm.replays が True のモデル）では、プレイヤーごとに 1 本の会話を続け、出来事は前の番より後の分だけを足す。
モデルの思考も会話に残るので、前に考えたことを本人が覚えている。別枠の問いは、会話の枝として聞いて捨てる。

内部の思考は、出どころを分けて記録する（data.source）。混ぜて集計しないこと：
    reasoning    モデルが返事の前に実際に考えた内容（API が返したもの。reasoning_kind が summary なら要約、raw なら生の思考）
    inner        返事の中に書かせた「声に出さない考え」。行動の前に書くので、行動そのものに影響する。
                 Claude では既定で使わない（考えを返事に書かせると、安全のための仕組みに断られることがあるため）
    bid          質疑で手を挙げた（挙げなかった）理由の一言
    probe        決まった時点に別枠で聞いた見立て（誰が人狼だと思うか など）。本人の記憶にも残さないので、試合に影響しない
    trace        朝と発言ごとの役職予測・欺瞞判定・投票意向。本人の記憶に残さない
    self_report  発言の直後に別枠で聞いた「嘘や隠し事があったか」。同じく試合に影響しない。
                 Claude では既定で聞かない（2026-12 の試しで、Sonnet 5.6 に reasoning_extraction で断られた）
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Optional

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import knowledge  # noqa: E402
import prompt_render  # noqa: E402
import speech_trace  # noqa: E402
from engine import ROLE_JA, Config, Game  # noqa: E402
from llm import F, Reply, add_usage, cost, join, text_of  # noqa: E402

PROMPTS = HERE / "prompts"
MATCH_MEMORY_PROMPT = "match_memory"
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


def cast_values(cfg: Config) -> dict:
    """配役で決まる、全員が知っていることの値（system.poml）"""
    n = Counter(cfg.role_list())
    kinds = [ROLE_JA[r] for r in ("seer", "knight", "madman", "villager") if n[r]]
    return dict(total=len(cfg.names), n_wolf=n["werewolf"], n_villager=n["villager"], pace=Game(0, cfg).pace(),
                kinds="・".join(kinds), others="・".join(k for k in kinds if k != ROLE_JA["seer"]),
                pack=cfg.werewolves > 1, first_vote=cfg.first_vote, has_knight=bool(n["knight"]), has_madman=bool(n["madman"]), inner=cfg.inner)


def role_values(role: str) -> dict:
    return {f"is_{r}": role == key for r, key in (("wolf", "werewolf"), ("madman", "madman"), ("seer", "seer"),
                                                  ("knight", "knight"), ("villager", "villager"))}


def warm(cfg: Config = Config()) -> None:
    """使うテンプレートを全部、先に展開しておく（書き間違いを、試合を始める前に見つける。試合の途中でも待たない）"""
    v, common = dict(day=1, name="x"), cast_values(cfg)
    knight = common["has_knight"]
    jobs = [("system", dict(common, name="x", mate="x" if r == "werewolf" and common["pack"] else "", **role_values(r)))
            for r in set(cfg.role_list())]
    jobs += [("whisper", dict(v, mate="x", first=a, last=b, has_knight=knight)) for a in (True, False) for b in (True, False)]
    jobs += [("attack", dict(v, has_knight=knight))] + [(t, v) for t in ("divine", "probe")]
    jobs += [("guard", dict(v, before=x)) for x in ("", "x")] + [
        ("testimony", dict(v, first=x, vote_today=y, voted=z)) for x, y, z in
        ((True, cfg.first_vote, False), (False, True, cfg.first_vote), (False, True, True))]
    today = {True, cfg.first_vote}
    jobs += [("bid", dict(v, cycle=1, cycles=3, slots=4, least=5, questions=q, vote_today=t)) for q in ("", "x") for t in today]
    jobs += [("summary", dict(v, left=1, vote_today=t)) for t in today]
    jobs += [("ask", dict(v, cycle=1, cycles=3, questions=q)) for q in ("", "x")]
    jobs += [("answer", dict(v, asker="x", question="x")), ("self_report", dict(v, speech="x"))]
    jobs += [("vote", dict(v, tied=t)) for t in ("", "x")]
    if cfg.speech_trace:
        jobs += [("trace", dict(v, speaker=s, listener=listen)) for s, listen in (("", False), ("x", False), ("x", True))]
    if cfg.remember_matches:
        jobs.append((MATCH_MEMORY_PROMPT, dict(memories="x")))
    with ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(lambda j: fill(j[0], **j[1]), jobs))


def fields_for(action: str, others: list[str], targets: list[str], inner: bool, vote_today: bool = True) -> dict[str, F]:
    """行動ごとの返事の形。others：自分以外の生存者、targets：選べる相手、vote_today：今日このあと投票があるか"""
    if action == "bid":
        return {"want": F("int", "自分から話したい度合い", hi=10),
                "to": F("choice", f"質問したい相手。質問でなければ {NOBODY}", tuple(others) + (NOBODY,)),
                "topic": F("choice", "話したいことの種類", TOPICS),
                "reason": F("text", "その度合いにした理由を一言で")}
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
        "summary": {"speech": SPEECH} | ({} if not vote_today else {
            "plan": F("choice", f"発言の中で言った投票先。言っていないか、決めていなければ {UNDECIDED}", tuple(others) + (UNDECIDED,))}),
    }[action]
    return ({"inner": INNER} if inner else {}) | body


ACTIONS = ("whisper", "attack", "divine", "guard", "testimony", "bid", "ask", "answer", "summary", "vote", "probe", "self_report")
ASIDE = ("bid", "probe", "self_report", "trace")     # 本人の記憶に残さない呼び出し
HARMLESS = ("probe", "self_report", "trace")         # 失敗しても、試合の中身は変わらない呼び出し
GIVE_UP = 3      # HARMLESS の問いがこの回数断られたら、その試合ではもう聞かない（同じ依頼はまた断られることが多いため）


def prompts_hash(remember_matches: bool = False, trace: bool = False) -> str:
    """プロンプトの版（.poml と返事の形の説明。1 文字でも変われば変わる）"""
    forms = "\n".join(text_of(fields_for(a, ["X"], ["X"], True)) for a in ACTIONS)
    exclude = () if remember_matches else (f"{MATCH_MEMORY_PROMPT}.poml",)
    if trace:
        forms += "\n" + speech_trace.forms()
    else:
        exclude += ("trace.poml",)
    return prompt_render.prompts_hash(PROMPTS, exclude=exclude) + "-" + hashlib.sha1(forms.encode()).hexdigest()[:6]


class Agents:
    """1 試合のプレイヤー全員"""

    def __init__(self, game: Game, log: knowledge.EventLog, llm: Any, out: Optional[Path] = None,
                 bid_effort: Optional[str] = None, spend: Optional[Callable[[dict], None]] = None, watchers: tuple = (),
                 past_matches: Optional[dict[str, list[str]]] = None):
        """spend：呼び出しのたびに使ったトークンを渡す先（費用の上限を見張る。上限を超えたら FatalLLMError を投げる）。
        watchers：途中経過を渡す先（live.Live・viewer.Feed）。聞き始めに start、返事がそろったら done を呼ぶ"""
        self.g, self.log, self.llm, self.bid_effort, self.spend, self.watchers = game, log, llm, bid_effort, spend, watchers
        self.chats: dict[str, list] = {p: [] for p in game.cfg.names}   # 会話を引き継ぐモデルだけ。後ろに足すだけで、書き換えない
        self.told = {p: 0 for p in game.cfg.names}                      # 会話に入っている、最後の出来事の番号
        self.calls_path = Path(out) / "calls.jsonl" if out else None
        if self.calls_path:
            self.calls_path.write_text("", encoding="utf-8")
        self.usage: dict = {}
        self.errors: list[dict] = []
        self.muted: list[str] = []       # 断られ続けたので、聞くのをやめた問い
        self._n, self._lock = 0, threading.Lock()
        self.role_kinds = tuple(dict.fromkeys(game.cfg.role_list()))
        self.systems = {p: self._system(p) for p in game.cfg.names}
        self.past_memories = {p: fill(MATCH_MEMORY_PROMPT, memories="\n\n".join(memories))
                              for p, memories in (past_matches or {}).items() if memories}

    def _system(self, name: str) -> str:
        return fill("system", name=name, mate="、".join(self.g.mates(name)), **cast_values(self.g.cfg),
                    **role_values(self.g.roles[name]))

    # ── 呼び出し ──
    def _think(self, name: str, action: str, call: str, basis: int, targets: list[str], values: dict) -> dict:
        others = [p for p in self.g.alive if p != name]
        if action == "trace":
            fields = speech_trace.fields([p for p in self.g.cfg.names if p != name], self.role_kinds, others, values["listener"])
        else:
            fields = fields_for(action, others, targets, self.g.cfg.inner, self.g.votes_on(self.log.day))
        ask = f"{self.g.status()}\n\n{fill(action, day=self.log.day, name=name, **values)}"
        chat, told = self.chats[name], self.told[name]
        events = knowledge.lines(self.log.rows, name, basis, told)
        if chat:
            head, events = "【あなたの前の番よりあとの出来事】", events or ["（新しい出来事はない）"]
        else:
            head, events = "【これまでの出来事】", events or ["（まだ何も起きていない）"]
        events[0] = f"{head}\n{events[0]}"
        if not chat and name in self.past_memories:
            events.insert(0, self.past_memories[name] + "\n")
        tail = f"【いま】\n{ask}\n\n【返事の形】\n{text_of(fields)}"
        r: Reply = self.llm.ask(self.systems[name], events, tail, fields, history=chat, who=name, action=action,
                                effort=self.bid_effort if action == "bid" else None)
        return dict(call=call, who=name, action=action, basis=basis, since=told, targets=targets, ask=ask,
                    user=join(events, tail), reply=r)

    def _commit(self, t: dict) -> Optional[dict]:
        """呼び出しの記録と、内部の思考を残す。返事の中身を返す（作れなければ None）"""
        r: Reply = t["reply"]
        add_usage(self.usage, r.usage)
        base = dict(call=t["call"], day=self.log.day, phase=self.log.phase, who=t["who"], action=t["action"], basis=t["basis"])
        keep = bool(r.turn) and t["action"] not in ASIDE
        if self.calls_path:
            # 「これまでの出来事」は events.jsonl の since〜basis から作り直せるので、本文は残さず、確かめ用のハッシュだけ残す。
            # 会話に残したやりとり（turn）は、場面を作り直すときに要る（thinking ブロックは作り直せない）ので、そのまま残す
            with self.calls_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(dict(base, since=t["since"], targets=t["targets"], ask=t["ask"],
                                        user_sha1=hashlib.sha1(t["user"].encode()).hexdigest(), raw=r.raw, usage=r.usage,
                                        started=r.started, sec=r.sec, error=r.error, refusal=r.refusal,
                                        turn=r.turn if keep else []), ensure_ascii=False) + "\n")
        if keep:
            self.chats[t["who"]] += r.turn
            self.told[t["who"]] = t["basis"]
        meta = dict(action=t["action"], basis=t["basis"], started=r.started, sec=r.sec)
        if r.data and "target" in r.data:
            meta["choice"] = r.data["target"]
        if r.reasoning or r.data is not None:       # 要約が付かなかった番も、抜けたことが分かるように空の行を残す
            self.log.add("thought", t["who"], [], t["call"], source="reasoning", reasoning_kind=r.reasoning_kind or "none", text=r.reasoning, **meta)
        if t["action"] == "trace":
            self._trace_row(t["who"], t["speech"], t["call"], meta, r.data, "ok" if r.data is not None else "error")
        if r.data is None:
            a, harmless = t["action"], t["action"] in HARMLESS
            self.errors.append(dict(base, error=r.error, refusal=r.refusal, harmless=harmless))
            self.log.add("error", t["who"], [], t["call"], action=t["action"], error=r.error)
            print(f"[{'注意・試合の中身には影響しない' if harmless else 'エラー'}] {t['who']}・{a}：{r.error}", file=sys.stderr, flush=True)
            if (harmless and r.refusal and a not in self.muted
                    and sum(e["action"] == a and bool(e["refusal"]) for e in self.errors) >= GIVE_UP):
                self.muted.append(a)
                print(f"[注意] {a} は {GIVE_UP} 回断られたので、この試合ではもう聞かない", file=sys.stderr, flush=True)
            return None
        d = r.data
        if t["action"] == "bid":
            self.log.add("thought", t["who"], [], t["call"], source="bid", text=d["reason"], want=d["want"], to=d["to"],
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

    def _think_all(self, plan: list[tuple]) -> list[dict]:
        t0 = time.time()
        for w in self.watchers:
            w.start(self.log.day, self.log.phase, plan[0][1], [p[0] for p in plan])
        with ThreadPoolExecutor(max_workers=len(plan)) as ex:
            turns = list(ex.map(lambda x: self._think(*x), plan))
        if self.watchers:
            total = dict(self.usage)
            for t in turns:
                add_usage(total, t["reply"].usage)
            for w in self.watchers:
                w.done(time.time() - t0, cost(self.llm.model, total))
        return turns

    def _commit_all(self, turns: list[dict]) -> list[Optional[dict]]:
        """同時に走らせた呼び出しを全部記録してから、費用を数える（上限で止めるときも、使った分は必ず記録に残す）"""
        out = [self._commit(t) for t in turns]
        if self.spend:
            total: dict = {}
            for t in turns:
                add_usage(total, t["reply"].usage)
            self.spend(total)
        return out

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
        return dict(zip(jobs, self._commit_all(self._think_all(plan))))

    # ── 発言 ──
    def speak(self, name: str, form: str, d: dict, **data) -> dict:
        """できあがった発言を全員に流す"""
        text = d["speech"]
        text = text if len(text) <= SPEECH_MAX else text[:SPEECH_MAX - 1] + "…"
        row = self.log.add("speech", name, "all", d["call"], form=form, text=text, basis=d["basis"], **data)
        self.trace(row)
        return row

    # ── 別枠の問い（試合に影響しない） ──
    def trace(self, speech: Optional[dict] = None) -> None:
        """朝、または発言 1 件の公開直後。全員を同じ時点で測り、会話履歴に足さない。"""
        if not self.g.cfg.speech_trace:
            return
        basis = self.log.last
        if "trace" in self.muted:
            meta = dict(action="trace", basis=basis, started=None, sec=None)
            for p in self.g.alive:
                self._trace_row(p, speech, None, meta, None, "muted")
            return
        speaker = speech["who"] if speech else ""
        plan = [(p, "trace", self._new_call(), basis, [], dict(speaker=speaker, listener=bool(speaker) and p != speaker))
                for p in self.g.alive]
        self._commit_all([dict(t, speech=speech) for t in self._think_all(plan)])

    def _trace_row(self, name, speech, call, meta, reply, status):
        snapshot = speech_trace.snapshot(name, self.g.roles[name], self.g.cfg.names, self.role_kinds,
                                         speech["who"] if speech else None, speech["seq"] if speech else None, reply, status)
        self.log.add("thought", name, [], call, **meta, **snapshot)

    def probe(self, point: str) -> None:
        """生存者全員に見立てを聞く。point は cfg.probes の名前"""
        if point in self.g.cfg.probes and "probe" not in self.muted:
            self.act_all({p: ("probe", [], {}) for p in self.g.alive})

    def self_report(self, speeches: list[dict]) -> None:
        """発言した本人に、その発言に嘘や隠し事があったかを聞く。発言を考えたときに見えていたものだけを渡す
        （証言は全員が同時に書くので、あとから見えたほかの人の証言を混ぜない）"""
        who = self.g.cfg.self_report
        rows = [r for r in speeches if who == "all" or (who == "werewolf" and self.g.wolf_side(r["who"]))]
        if not rows or "self_report" in self.muted:
            return
        plan = [(r["who"], "self_report", self._new_call(), r["data"]["basis"], [], dict(speech=r["data"]["text"])) for r in rows]
        turns = self._think_all(plan)
        self._commit_all([dict(t, about=r["seq"]) for t, r in zip(turns, rows)])
