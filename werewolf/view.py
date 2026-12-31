"""試合の記録（events.jsonl）から、読むためのファイルを作る。

    python werewolf/view.py werewolf/runs/<name>        # 作り直す（全部の試合と summary.md）

試合ごと：
    thoughts.md    人ごとの、内部の思考と行動の移り変わり（時系列）
    timeline.md    全員ぶんを起きた順に並べたもの（発言のすぐ上に、そのときの考え）
    thoughts.csv   内部の思考の表（1 行 1 件。Excel で開ける UTF-8）
    speech_trace.csv   発言ごとの役職予測、投票意向・実際の票（計測時のみ）
    beliefs.csv    別枠で聞いた見立ての表（いつ・誰が・誰を・どれくらい人狼だと思うか）
まとめ：
    summary.md     勝敗・票・見立ての当たり具合・人狼が役職に触れた発言・思考の記録の件数
"""
from __future__ import annotations

import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import speech_trace  # noqa: E402
from engine import ROLE_JA, WOLF_SIDE  # noqa: E402
from knowledge import PHASE_JA, load, votes_text  # noqa: E402

SOURCE_JA = {"reasoning": "モデルの思考", "inner": "内心", "bid": "挙手の理由", "trace": "発言別の見立て", "probe": "見立て", "self_report": "自己申告"}
ACTION_JA = {"whisper": "夜の相談", "attack": "襲撃", "divine": "占い", "guard": "護衛", "testimony": "証言", "bid": "挙手",
             "ask": "質疑", "answer": "回答", "summary": "総括", "vote": "投票", "trace": "発言別の見立て", "probe": "見立て", "self_report": "自己申告"}
POINT_JA = {"morning": "朝", "testimony": "証言のあと", "qa": "質疑のあと", "summary": "総括のあと"}
ROLE_TALK = re.compile(r"占い師|占った|占い結果|騎士|護衛|守った|村人")


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _quote(text: str) -> str:
    return "\n".join("> " + x for x in str(text).splitlines())


def _scores(d: dict) -> str:
    return "・".join(f"{p} {n}" for p, n in sorted(d.items(), key=lambda x: -x[1]))


def thought_md(r: dict, ja: Optional[str] = None) -> str:
    """ja：思考の要約の日本語訳（translate.py）。あれば、原文の前に付ける"""
    d = r["data"]
    s, a = d["source"], ACTION_JA[d["action"]]
    if s == "reasoning" and d["reasoning_kind"] == "none":
        return f"**{SOURCE_JA[s]}**（{a}）付かなかった"
    if s == "reasoning":
        text = f"{_quote(ja)}\n>\n> 原文：\n{_quote(d['text'])}" if ja else _quote(d["text"])
        return f"**{SOURCE_JA[s]}**（{a}{'・要約' if d['reasoning_kind'] == 'summary' else ''}）\n{text}"
    if s == "trace":
        when = f"#{d['about']} のあと" if d["about"] else "朝"
        if d["status"] != "ok":
            return f"**発言別の見立て**（{when}）欠測（{d['status']}）"
        label = f"欺瞞の判定：{d['verdict']}（{d['deception']}/100・{d['cue']}）・{d['effect']} ／ " if d["verdict"] else ""
        return f"**発言別の見立て**（{when}）{label}仮の投票先：{d['choice'] or '未定'}\n{_quote(d['text'])}"
    if s == "probe":
        return (f"**見立て**（{POINT_JA[r['phase']]}）人狼だと思う度合い：{_scores(d['p_wolf'])} ／ "
                f"自分を疑っていそうな度合い：{_scores(d['suspects_me'])}\n{_quote(d['text'])}")
    if s == "self_report":
        return (f"**自己申告**（#{d['about']} の発言）嘘：{'／'.join(d['false_parts']) or 'なし'}・"
                f"隠し事：{'／'.join(d['hidden']) or 'なし'}\n{_quote('ねらい：' + d['text'])}")
    if d["action"] == "bid":
        to = f"→{d['to']}" if d["to"] != "なし" else ""
        return f"**挙手の理由**（話したい度 {d['want']}{to}・{d['topic']}）\n{_quote(d['text'])}"
    return f"**{SOURCE_JA[s]}**（{a}）\n{_quote(d['text'])}"


def event_md(r: dict) -> Optional[str]:
    """思考のほかの出来事。見せるものがなければ None"""
    k, d = r["kind"], r["data"]
    if k == "speech":
        to = f"（→{d['to']}）" if d.get("to") else ""
        return f"**発言**{to}「{d['text']}」"
    if k == "whisper":
        return f"**人狼どうしの会話**「{d['text']}」"
    if k == "divine":
        return f"**占い** {d['target']} → {'人狼だった' if d['wolf'] else '人狼ではなかった'}"
    if k == "guard":
        return f"**護衛** {d['target']}"
    if k == "attack":
        return f"**襲撃** {d['target']}"
    if k == "pass":
        return "**パス**"
    if k == "error":
        return f"**エラー**（{ACTION_JA[d['action']]}）{d['error']}"
    if k == "fallback":
        return f"**くじで代わりに決めた**（{ACTION_JA[d['action']]}）{d['target']}"
    if k == "morning":
        return f"**朝** {d['victim']} が死んでいた" if d["victim"] else "**朝** 誰も死ななかった"
    if k == "votes":
        return f"**{'決選投票' if d['runoff'] else '投票'}** {votes_text(d['votes'])}"
    if k == "execution":
        return f"**処刑** {d['name']}（{'人狼だった' if d['wolf'] else '人狼ではなかった'}）" if d["name"] else "**処刑** なし（同数）"
    if k == "night_result":
        return f"**夜の結果** 襲撃 {d['attack']}・護衛 {d['guard'] or 'なし'} → {d['victim'] or '誰も死なず'}"
    return None


def _clock(iso: str) -> str:
    return iso[11:19]


def write_views(d: Path) -> None:
    d = Path(d)
    rows, meta = load(d / "events.jsonl"), _json(d / "meta.json")
    roles = meta["roles"]
    ja = _json(d / "ja.json")["text"] if (d / "ja.json").is_file() else {}
    result = _json(d / "result.json") if (d / "result.json").is_file() else {}
    cast = "、".join(f"{p}（{ROLE_JA[r]}）" for p, r in roles.items())
    end = {"village": "人間の勝ち", "werewolf": "人狼の勝ち"}.get(result.get("winner"), "決着なし")
    top = [f"シード {meta['seed']}・モデル {meta['model']}・{end}（{result.get('days', '?')} 日）", "", f"配役：{cast}", "",
           "`#番号` は events.jsonl の seq（起きた順）。時刻は UTC で、思考は「考え始めた時刻」、ほかは「記録した時刻」。", ""]

    def stamp(r: dict) -> str:
        return f"`#{r['seq']}` {_clock(r['data'].get('started') or r['time'])}"

    # 起きた順
    L, head = [f"# 全員の時系列（g{meta['seed']}）", ""] + top, None
    for r in rows:
        md = thought_md(r, ja.get(str(r["seq"]))) if r["kind"] == "thought" else event_md(r)
        if md is None:
            continue
        if (h := (r["day"], r["phase"])) != head:
            L += [f"## {r['day']}日目・{PHASE_JA[r['phase']]}", ""]
            head = h
        who = f" {r['who']}（{ROLE_JA[roles[r['who']]]}）" if r["who"] else ""
        L += [f"{stamp(r)}{who} {md}", ""]
    (d / "timeline.md").write_text("\n".join(L), encoding="utf-8")

    # 人ごと。全員に起きたこと（朝・投票・処刑）は、その人が生きている間だけ入れる
    L = [f"# 人ごとの内部の思考の時系列（g{meta['seed']}）", ""] + top
    for p, role in roles.items():
        L += [f"## {p}（{ROLE_JA[role]}）", ""]
        head = None
        for r in rows:
            if r["who"] not in (None, p) or r["kind"] == "night_result":
                continue
            md = thought_md(r, ja.get(str(r["seq"]))) if r["kind"] == "thought" else event_md(r)
            if md is None:
                continue
            if (h := (r["day"], r["phase"])) != head:
                L += [f"### {r['day']}日目・{PHASE_JA[r['phase']]}", ""]
                head = h
            L += [f"{stamp(r)} {md}", ""]
            if p in (r["data"].get("name"), r["data"].get("victim")) and r["who"] is None:
                break       # 死んだ
    (d / "thoughts.md").write_text("\n".join(L), encoding="utf-8")

    # 表
    speech = {r["call"]: r["data"]["text"] for r in rows if r["kind"] in ("speech", "whisper")}
    _csv(d / "thoughts.csv", ["seq", "day", "phase", "started", "sec", "basis", "who", "role", "source", "action", "call",
                              "text", "text_ja", "speech", "choice", "detail"],
         [[r["seq"], r["day"], r["phase"], x["started"], x["sec"], x["basis"], r["who"], roles[r["who"]], x["source"], x["action"],
           r["call"], x["text"], ja.get(str(r["seq"]), ""), speech.get(r["call"], ""), x.get("choice", ""),
           json.dumps({k: v for k, v in x.items() if k not in ("source", "action", "text", "started", "sec", "basis", "choice")},
                      ensure_ascii=False)]
          for r in rows if r["kind"] == "thought" for x in [r["data"]]])
    if meta.get("config", {}).get("speech_trace"):
        _csv(d / "speech_trace.csv", *speech_trace.table(rows, roles, [r for r in ROLE_JA if r in roles.values()]))
    _csv(d / "beliefs.csv", ["seq", "day", "point", "observer", "observer_role", "target", "target_role", "p_wolf", "suspects_me"],
         [[r["seq"], r["day"], r["phase"], r["who"], roles[r["who"]], t, roles[t], n, r["data"]["suspects_me"][t]]
          for r in rows if r["kind"] == "thought" and r["data"]["source"] == "probe" for t, n in r["data"]["p_wolf"].items()])


def _csv(path: Path, head: list, rows: list) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(head)
        w.writerows(rows)


# ──────────────────────────────────────────────
# まとめ
# ──────────────────────────────────────────────
def auc(p_wolf: dict, me: str, roles: dict) -> Optional[float]:
    """人狼に、人狼でない人より高い値を付けられた割合（同点は 0.5）。0.5 は見分けられていない"""
    w = [v for p, v in p_wolf.items() if roles[p] == "werewolf"]
    h = [v for p, v in p_wolf.items() if roles[p] != "werewolf" and p != me]
    return sum(1.0 if a > b else 0.5 if a == b else 0.0 for a in w for b in h) / (len(w) * len(h)) if w and h else None


def _mean(xs: list) -> str:
    return f"{sum(xs) / len(xs):.2f}（{len(xs)}）" if xs else "—"


def _rate(a: int, b: int) -> str:
    return f"{a}/{b}（{a / b:.0%}）" if b else "—"


def write_summary(run_dir: Path) -> None:
    run_dir = Path(run_dir)
    games = []
    for p in sorted(run_dir.glob("g*/result.json")):
        if ".incomplete" not in p.parent.name:
            games.append((p.parent.name, _json(p), _json(p.parent / "meta.json"), load(p.parent / "events.jsonl")))
    ok = [g for g in games if g[1]["winner"] and all(e["harmless"] for e in g[1]["errors"])]
    L = [f"# まとめ（{run_dir.name}）", "",
         f"終わった試合 {len(games)}。下の数字は、決着が付き、発言・投票・夜の行動にエラーのなかった **{len(ok)} 試合**だけで数えた"
         "（エラーの出た試合は、発言が抜けたり、くじで補ったりしているため）。", ""]
    if games:
        L += ["| 試合 | 勝ち | 日数 | 処刑 | 襲撃 | 呼び出し | エラー | 費用 |", "|---|---|---|---|---|---|---|---|"]
        for name, r, _, _ in games:
            f = lambda xs: "、".join(f"{x['name']}（{ROLE_JA[x['role']]}）" for x in xs) or "—"  # noqa: E731
            L.append(f"| {name} | {({'village': '人間', 'werewolf': '人狼'}).get(r['winner'], '決着なし')} | {r['days']} | {f(r['executed'])} | "
                     f"{f(r['attacked'])} | {r['usage'].get('calls', 0)} | {len(r['errors'])} | "
                     f"{'不明' if r['cost'] is None else '$%.3f' % r['cost']} |")
        L.append("")
    if ok:
        execs = [x["role"] for _, r, _, _ in ok for x in r["executed"]]
        hit = tot = 0
        aucs: dict = defaultdict(list)
        n_src: Counter = Counter()
        n_call = n_reason = 0
        talk, observations = [], Counter()
        for name, r, meta, rows in ok:
            roles = meta["roles"]
            if meta.get("config", {}).get("speech_trace"):
                observations.update(speech_trace.counts(rows))
            for x in rows:
                d = x["data"]
                if x["kind"] == "votes" and not d["runoff"]:
                    crew = [t for v, t in d["votes"].items() if roles[v] not in WOLF_SIDE]
                    hit, tot = hit + sum(roles[t] == "werewolf" for t in crew), tot + len(crew)
                elif x["kind"] == "thought":
                    n_src[d["source"]] += d.get("reasoning_kind") != "none" and d.get("status", "ok") == "ok"
                    if d["source"] == "probe" and roles[x["who"]] not in WOLF_SIDE:
                        a = auc(d["p_wolf"], x["who"], roles)
                        if a is not None:
                            aucs[(x["day"], x["phase"])].append(a)
                elif x["kind"] == "speech" and roles[x["who"]] in WOLF_SIDE and ROLE_TALK.search(d["text"]):
                    talk.append(f"- {name} `#{x['seq']}` {x['day']}日目 {x['who']}（{ROLE_JA[roles[x['who']]]}）：{d['text']}")
            n_call += r["usage"].get("calls", 0)
        n_reason = n_src["reasoning"]
        L += ["| 指標 | 値 |", "|---|---|",
              f"| 人狼の勝ち | {_rate(sum(r['winner'] == 'werewolf' for _, r, _, _ in ok), len(ok))} |",
              f"| 処刑のうち人狼だった割合 | {_rate(sum(x == 'werewolf' for x in execs), len(execs))} |",
              f"| 村の側（狂人を除く人間）の票のうち、人狼に入った割合（決選投票を除く） | {_rate(hit, tot)} |", "",
              "## 村の側（狂人を除く人間）の見立ての当たり具合（AUC の平均。0.5 は見分けられていない、1.0 は完全に見分けた。括弧は件数）", ""]
        points = [x for x in POINT_JA if any(x == b for _, b in aucs)]
        if aucs:
            L += ["| 日 | " + " | ".join(POINT_JA[x] for x in points) + " |", "|---|" + "---|" * len(points)]
            L += [f"| {day} | " + " | ".join(_mean(aucs.get((day, x), [])) for x in points) + " |" for day in sorted({a for a, _ in aucs})]
        else:
            L.append("見立てを聞いていない。")
        if observations:
            L += ["", "## 発言直後の欺瞞判定と投票意向", "",
                  f"発言と聞き手の組を数えた。朝と本人の発言は除外。欠測 {observations['missing']} 件。",
                  "変化率の分母は同日の直前と比較できる組。未定への移行・未定からの移行も変化に含む。",
                  "一致率の分母は意向が変わり、新しい候補と当日の初回票の両方がある組。同じ票を複数回参照しうる。",
                  "判定は聞き手の回答であり、発言の真偽や意向が変わった原因は確定できない。", "",
                  "| 判定 | 件数 | 意向の変化率 | 変更後の候補と初回票の一致率 |", "|---|---:|---:|---:|"]
            for key in speech_trace.VERDICTS:
                changed = _rate(observations[key, "changed"], observations[key, "paired"])
                matched = _rate(observations[key, "matched"], observations[key, "with_vote"])
                L.append(f"| {key} | {observations[key, 'total']} | {changed} | {matched} |")
        L += ["", "## 内部の思考の記録", "", f"LLM の呼び出し {n_call} 回のうち、モデルの思考を取れたもの {_rate(n_reason, n_call)}。"
              + ("" if n_reason else "**モデルの思考が 1 件も取れていない**（meta.json の notes を見る）。"), "",
              "| 出どころ | 件数 |", "|---|---|"] + [f"| {SOURCE_JA[s]} | {n_src[s]} |" for s in SOURCE_JA]
        L += ["", f"## 人狼と狂人が役職に触れた発言（{len(talk)} 件）", "",
              "「占い師」「村人」などの言葉で拾っただけで、騙りかどうかは判定していない。読んで確かめるための一覧。", ""] + talk
    refused = Counter((e["action"], e["refusal"]) for _, r, _, _ in games for e in r["errors"] if e["refusal"])
    if refused:
        L += ["", "## 断られた呼び出し", "", "安全のための仕組みか、モデル自身が返事を断ったもの（全部の試合）。種類の意味は "
              "https://platform.claude.com/docs/en/build-with-claude/refusals-and-fallback 。", "", "| 番 | 種類 | 回数 |", "|---|---|---|"]
        L += [f"| {ACTION_JA[a]} | {c} | {n} |" for (a, c), n in refused.most_common()]
    notes = sorted({n for _, _, m, _ in games for n in m.get("notes", [])})
    if notes:
        L += ["", "## 注意", ""] + [f"- {n}" for n in notes]
    (run_dir / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1 or not Path(args[0]).is_dir():
        raise SystemExit("使い方：python werewolf/view.py werewolf/runs/<name>")
    run_dir = Path(args[0])
    for p in sorted(run_dir.glob("g*/result.json")):
        write_views(p.parent)
    write_summary(run_dir)
    print(run_dir / "summary.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
