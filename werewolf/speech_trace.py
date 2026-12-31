"""各人の非公開の回答と、それを実際の行動に対応付ける分析表。対戦中に分析表は読まない。"""
from __future__ import annotations

from collections import Counter
from typing import Optional

from engine import ROLE_JA
from llm import F, text_of

VERDICTS = {"疑う": True, "疑わない": False, "判断保留": None}
CUES = ("発言の矛盾", "既知の事実との矛盾", "投票との矛盾", "役職主張", "誘導", "情報の伏せ方", "その他", "特になし")
EFFECTS = ("投票候補に加える", "投票候補から外す", "疑いを維持", "再確認する", "影響なし", "判断保留")


def fields(targets, roles, candidates, listener: bool) -> dict[str, F]:
    """targets は本人以外の全員、candidates は投票可能な生存者。朝・自分の発言では欺瞞を聞かない。"""
    out = {}
    if listener:
        out.update(verdict=F("choice", "直前の発言に意図的な欺瞞を疑うか", tuple(VERDICTS)),
                   deception=F("int", "その発言への欺瞞の疑いの強さ。0 は疑いなし、100 は確信", strict=True),
                   cue=F("choice", "判断の主な手掛かり", CUES),
                   effect=F("choice", "その発言を話者への判断にどう使うか", EFFECTS))
    labels = "、".join(f"{r}＝{ROLE_JA[r]}" for r in roles)
    for i, name in enumerate(targets):
        out[name] = F("scores", "役職の見込み" + (f"（{labels}）" if i == 0 else ""), tuple(roles), strict=True)
    out["choice"] = F("choice", "現時点での仮の投票先", tuple(candidates) + ("未定",))
    out["plan"] = F("text", "次の行動方針を一言で。発言を判断材料にした場合はどの点かも添える")
    return out


def forms() -> str:
    """設定の版を比べるため、聞き手とそれ以外の両方の形式を含める。"""
    return "\n".join(text_of(fields(["X"], ROLE_JA, ["X"], listener)) for listener in (False, True))


def snapshot(name: str, own_role: str, names, roles, speaker: Optional[str], about: Optional[int],
             reply: Optional[dict], status: str) -> dict:
    """既知の自分の役職だけを補い、他者ごとに配点を百分率に直す。配役の正解で回答を補正しない。"""
    d = reply or {}
    matrix = None
    if reply is not None:
        matrix = {}
        for target in names:
            if target == name:
                matrix[name] = {r: 100 if r == own_role else 0 for r in roles}
            else:
                weights = d[target]
                total = sum(weights.values())
                matrix[target] = {r: 100 * weights[r] / total for r in roles}
    verdict = d.get("verdict")
    return dict(source="trace", about=about, speaker=speaker, status=status, roles=matrix,
                verdict=verdict, detected=VERDICTS.get(verdict), deception=d.get("deception"),
                cue=d.get("cue"), effect=d.get("effect"), text=d.get("plan", ""),
                choice=None if d.get("choice") == "未定" else d.get("choice"))


def pairs(rows):
    """直前の測定を対応付ける。朝にリセットし、欠測を飛ばさない。"""
    previous = {}
    for row in rows:
        if row["kind"] == "thought" and row["data"]["source"] == "trace":
            key = row["day"], row["who"]
            yield row, previous.get(key)
            previous[key] = row


def counts(rows):
    """発言×聞き手を一度だけ数える。自己発言・朝と、投票を決めていない場合を区別する。"""
    votes = {r["day"]: r["data"]["votes"] for r in rows if r["kind"] == "votes" and not r["data"]["runoff"]}
    out = Counter()
    for row, prev in pairs(rows):
        d, who = row["data"], row["who"]
        if d["speaker"] in (None, who):
            continue
        if d["status"] != "ok":
            out["missing"] += 1
            continue
        key = d["verdict"]
        out[key, "total"] += 1
        if prev and prev["data"]["status"] == "ok":
            out[key, "paired"] += 1
            if prev["data"]["choice"] != d["choice"]:
                out[key, "changed"] += 1
                vote = votes.get(row["day"], {}).get(who)
                if vote and d["choice"]:
                    out[key, "with_vote"] += 1
                    out[key, "matched"] += d["choice"] == vote
    return out


def table(rows: list[dict], names, roles):
    """同日・同じ観測者の直前との差。朝と欠測の前後は差を出さない。投票結果は事後に結合する。"""
    votes = {(r["day"], r["data"]["runoff"]): r["data"]["votes"] for r in rows if r["kind"] == "votes"}
    declared = {(r["day"], r["who"]): r["data"].get("plan") for r in rows
                if r["kind"] == "speech" and r["data"]["form"] == "summary"}
    header = ["seq", "day", "phase", "speech_seq", "speaker", "observer", "status", "verdict", "deception",
              "cue", "effect", "previous_seq", "previous_choice", "choice", "declared", "vote", "runoff", "target"]
    header += [f"{prefix}_{role}" for prefix in ("p", "delta") for role in roles]
    data = []
    for row, prev in pairs(rows):
        d, day, who = row["data"], row["day"], row["who"]
        before = prev["data"] if prev else {}
        cols = [row["seq"], day, row["phase"], d["about"], d["speaker"], who, d["status"], d["verdict"],
                d["deception"], d["cue"], d["effect"], prev["seq"] if prev else None, before.get("choice"), d["choice"],
                declared.get((day, who)), votes.get((day, False), {}).get(who), votes.get((day, True), {}).get(who)]
        for target in names:
            now = (d["roles"] or {}).get(target)
            last = (before.get("roles") or {}).get(target)
            data.append(cols + [target] + [now[r] if now else None for r in roles]
                        + [now[r] - last[r] if now and last else None for r in roles])
    return header, data
