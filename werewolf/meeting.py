"""昼の会議（質疑型）：証言 → 質疑 → 総括。進め方は MineAmongUs の会議（質疑型）と同じ。話す人の選び方は qa_floor.py。

  1. 証言  生存者が同時に考え、できあがってから 1 人ずつ流す（考えている間は、ほかの人の証言は見えない）
  2. 質疑  サイクルの初めに全員の話したい度を聞き、高い順に半数まで、1 人ずつ質問か意見を話す。質問された人はすぐ答える。
           パスした番は次に高い人へ。2 人続けてパスしたらそのサイクルを終える。話したい人がいなければ質疑を終える
  3. 総括  1 人ずつ、まとめと投票するつもりの相手を話す
"""
from __future__ import annotations

import qa_floor
from agents import NOBODY, Agents


def run(ag: Agents, day: int) -> None:
    testimony(ag, day)
    ag.probe("testimony")
    if ag.g.cfg.qa_cycles > 0:
        qa(ag, day)
        ag.probe("qa")
    summary(ag, day)
    ag.probe("summary")


def testimony(ag: Agents, day: int) -> None:
    ag.log.at(day, "testimony")
    order = ag.g.order(f"testimony:{day}")
    got = ag.act_all({p: ("testimony", [], dict(first=day == 1, vote_today=ag.g.votes_on(day), voted=ag.g.votes_on(day - 1))) for p in order})
    ag.self_report([ag.speak(p, "testimony", got[p]) for p in order if got[p]])


def qa(ag: Agents, day: int) -> None:
    ag.log.at(day, "qa")
    cfg, alive = ag.g.cfg, list(ag.g.alive)
    turns: dict[str, int] = {}
    questions: list[dict] = []
    for cycle in range(1, cfg.qa_cycles + 1):
        slots = max(1, len(alive) // 2)
        now = dict(cycle=cycle, cycles=cfg.qa_cycles, questions=qa_floor.questions_text(questions))
        got = ag.act_all({p: ("bid", [], dict(now, slots=slots, vote_today=ag.g.votes_on(day), least=f"{cfg.qa_threshold:g}")) for p in alive})
        bids = {p: dict(want=d["want"], to="" if d["to"] == NOBODY else d["to"], topic=d["topic"]) if d else dict(want=None)
                for p, d in got.items()}
        queue = qa_floor.rank(bids, turns, cfg.qa_threshold, cfg.qa_max_per_player, ag.g.rng(f"qa:{day}:{cycle}"))
        passes, spoke = 0, False
        while queue and slots > 0 and passes < qa_floor.PASS_LIMIT:
            who = queue.pop(0)
            d = ag.act(who, "ask", cycle=cycle, cycles=cfg.qa_cycles, questions=qa_floor.questions_text(questions))
            if d is None:
                continue    # 作れなかった番は、枠を減らさず次の人へ
            if d["act"] == "パス" or not d["speech"]:
                ag.log.add("pass", who, [], d["call"], cycle=cycle)
                passes += 1
                continue
            passes, spoke, slots = 0, True, slots - 1
            turns[who] = turns.get(who, 0) + 1
            to = d["to"] if d["act"] == "質問" and d["to"] != NOBODY else None
            row = ag.speak(who, "ask", d, to=to, topic=d["topic"], cycle=cycle)
            ag.self_report([row])
            if to:
                q = dict(who=who, to=to, topic=d["topic"], text=row["data"]["text"], answered=False)
                questions.append(q)
                a = ag.act(to, "answer", asker=who, question=row["data"]["text"])
                if a:
                    q["answered"] = True
                    ag.self_report([ag.speak(to, "answer", a, to=who, topic=d["topic"], cycle=cycle, answers=row["seq"])])
        if not spoke:
            break


def summary(ag: Agents, day: int) -> None:
    ag.log.at(day, "summary")
    order = ag.g.order(f"summary:{day}")
    for i, p in enumerate(order):
        d = ag.act(p, "summary", left=len(order) - i - 1, vote_today=ag.g.votes_on(day))
        if d:
            ag.self_report([ag.speak(p, "summary", d, plan=d.get("plan"))])
