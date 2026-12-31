"""テキスト人狼を回す（説明は README.md）。

    python werewolf/play.py --name try --games 1 --model claude-sonnet-5-6 --max-cost 5   # 本物のモデル
    python werewolf/play.py --name flow --games 1 --fake                                # 偽物のモデル（流れの確認。API なし）

同じ --name でもう一度打つと、終わった試合を飛ばして続きから回す。出力は werewolf/runs/<name>/g<シード>/ 。
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any, Callable, Optional

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import agents  # noqa: E402
import knowledge  # noqa: E402
import live  # noqa: E402
import llm as llm_mod  # noqa: E402
import match_memory  # noqa: E402
import meeting  # noqa: E402
import translate  # noqa: E402
import view  # noqa: E402
import viewer  # noqa: E402
from engine import CASTS, Config, Game  # noqa: E402

RUNS = HERE / "runs"


# ──────────────────────────────────────────────
# 1 試合
# ──────────────────────────────────────────────
def pick(ag: agents.Agents, name: str, action: str, targets: list[str], d: Optional[dict]) -> str:
    """選んだ相手。返事を作れなかったら、くじで決めて印を残す（この試合は集計で除ける。result.json の errors）"""
    if d:
        return d["target"]
    t = ag.g.rng(f"fallback:{ag.log.day}:{ag.log.phase}:{action}:{name}").choice(targets)
    ag.log.add("fallback", name, [], action=action, target=t)
    return t


def night(ag: agents.Agents, day: int) -> Optional[str]:
    """夜。死んだ人（いなければ None）。0 日目は襲撃も護衛もなく、占いはくじの相手"""
    g, log = ag.g, ag.log
    log.at(day, "night")
    seer, knight, wolves = g.holder("seer"), g.holder("knight"), g.order(f"wolves:{day}", g.wolves())
    if day == 0:
        first = g.first_divine()
        if first:
            log.add("divine", seer, [seer], target=first, wolf=g.divine(first))
        if g.cfg.whisper and len(wolves) == 2:
            for i, w in enumerate(wolves):
                d = ag.act(w, "whisper", mate=wolves[1 - i], first=True, last=i == 1, has_knight=bool(g.cfg.knights))
                if d:
                    log.add("whisper", w, wolves, d["call"], text=d["speech"])
        return None

    jobs = {}
    if seer and g.divine_targets():
        jobs[seer] = ("divine", g.divine_targets(), {})
    if knight and g.guard_targets():
        jobs[knight] = ("guard", g.guard_targets(), dict(before=g.last_guard or ""))
    got, guard = ag.act_all(jobs), None
    for p, (action, targets, _) in jobs.items():
        t, call = pick(ag, p, action, targets, got[p]), (got[p] or {}).get("call")
        if action == "divine":
            log.add("divine", p, [p], call, target=t, wolf=g.divine(t))
        else:
            guard = t
            log.add("guard", p, [p], call, target=t)

    prey = g.attack_targets()
    if g.cfg.whisper and len(wolves) == 2:     # 2 人目の選んだ相手を襲う（1 人目の話を聞いてから決める）
        for i, w in enumerate(wolves):
            d = ag.act(w, "whisper", prey, mate=wolves[1 - i], first=False, last=i == 1, has_knight=bool(g.cfg.knights))
            attack = pick(ag, w, "whisper", prey, d)
            if d:
                log.add("whisper", w, wolves, d["call"], text=f"{d['speech']}（襲う相手：{attack}）", target=attack)
        chosen_by = wolves[1]
    else:
        chosen_by = wolves[0]
        attack = pick(ag, chosen_by, "attack", prey, ag.act(chosen_by, "attack", prey, has_knight=bool(g.cfg.knights)))
    log.add("attack", chosen_by, wolves, target=attack)
    victim = g.resolve_night(attack, guard)
    log.add("night_result", None, [], attack=attack, guard=guard, victim=victim)
    return victim


def vote(ag: agents.Agents, day: int) -> None:
    g, log = ag.g, ag.log
    log.at(day, "vote")
    tied: list[str] = []
    for runoff in (False, True):
        if runoff:
            log.at(day, "runoff")
        pool = tied or g.alive
        jobs = {p: ("vote", [x for x in pool if x != p], dict(tied="、".join(tied))) for p in g.alive}
        got = ag.act_all(jobs)
        votes = {p: pick(ag, p, "vote", jobs[p][1], got[p]) for p in g.alive}
        log.add("votes", None, "all", votes=votes, runoff=runoff)
        tied = g.top(votes)
        if len(tied) == 1:
            break
    log.at(day, "execution")
    name = tied[0] if len(tied) == 1 else None
    log.add("execution", None, "all", name=name, wolf=g.execute(name) if name else None)


def play_game(seed: int, llm: Any, out: Path, cfg: Config = Config(), bid_effort: Optional[str] = None,
              spend: Optional[Callable[[dict], None]] = None, show: str = "off", label: str = "",
              *, past_matches: Optional[dict[str, list[str]]] = None) -> dict:
    """1 試合を最後まで回し、記録を out に残す。結果（result.json の中身）を返す。show・label：途中経過の出し方（live.py）"""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    g = Game(seed, cfg)
    screen = live.Live(show, g.roles, label)
    log = knowledge.EventLog(out / "events.jsonl", screen.event)
    ag = agents.Agents(g, log, llm, out, bid_effort, spend, past_matches=past_matches)
    meta = dict(settings(llm, cfg, bid_effort), seed=seed, roles=g.roles, reasoning_summary=llm.summary,
                started=knowledge.now(), systems=ag.systems)
    if cfg.remember_matches:
        meta["past_memories"] = ag.past_memories
    write_json(out / "meta.json", meta)
    ag.watchers = (screen, viewer.Feed(out, meta, log))
    night(ag, 0)
    victim, winner, day = None, None, 0
    while winner is None and day < cfg.max_days:
        day += 1
        log.at(day, "morning")
        if day > 1:     # 1 日目の朝は、まだ誰も襲われていない
            log.add("morning", None, "all", victim=victim)
        ag.probe("morning")
        ag.trace()
        meeting.run(ag, day)
        if g.votes_on(day):
            vote(ag, day)
        winner = g.winner()
        if winner is None:
            victim = night(ag, day)
            winner = g.winner()
    log.at(day, "end")
    log.add("end", None, [], winner=winner, alive=list(g.alive), roles=g.roles)
    if llm.notes:       # 途中で落とした機能（思考の要約など）
        write_json(out / "meta.json", dict(meta, notes=list(llm.notes)))
    result = dict(seed=seed, winner=winner, days=day, executed=[dict(name=p, role=g.roles[p]) for p in g.executed],
                  attacked=[dict(name=p, role=g.roles[p]) for p in g.attacked], errors=ag.errors, muted=ag.muted, usage=ag.usage,
                  cost=llm_mod.cost(llm.model, ag.usage), ended=knowledge.now())
    write_json(out / "result.json", result)
    view.write_views(out)
    viewer.finish(out)
    return result


def write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


# ──────────────────────────────────────────────
# 続けて回す
# ──────────────────────────────────────────────
def settings(llm: Any, cfg: Config, bid_effort: Optional[str]) -> dict:
    """試合の条件。1 つのフォルダには、これが同じ試合だけを入れる"""
    return json.loads(json.dumps(dict(config=cfg.dump(), model=llm.model, api=llm.api, effort=llm.effort,
                                      bid_effort=bid_effort, prompts=agents.prompts_hash(cfg.remember_matches, cfg.speech_trace))))


def check_same(run_dir: Path, new: dict) -> None:
    for p in sorted(run_dir.glob("g*/meta.json")):
        old = json.loads(p.read_text(encoding="utf-8"))
        diff = [k for k in new if old.get(k) != new[k]]
        if diff and (p.parent / "result.json").is_file() and ".incomplete" not in p.parent.name:
            raise SystemExit(f"{p.parent} と条件が違う（{'・'.join(diff)}）。条件を替えるときは --name も替える")


def half_views(d: Path) -> None:
    """途中で止まった試合も、そこまでを読めるようにする"""
    if (d / "meta.json").is_file():
        view.write_views(d)
        viewer.finish(d)


def spent_so_far(run_dir: Path, model: str) -> float:
    """このフォルダで使った費用（終わった試合と、途中で止まった試合）"""
    total: dict = {}
    for p in run_dir.glob("g*/calls.jsonl"):
        for x in p.read_text(encoding="utf-8").splitlines():
            llm_mod.add_usage(total, json.loads(x)["usage"])
    return (llm_mod.cost(model, total) or 0.0) + sum(translate.read(p.parent)["cost"] or 0 for p in run_dir.glob("g*/ja.json"))


def set_aside(d: Path) -> None:
    """途中で止まった試合のフォルダを、消さずに名前を変えてよける"""
    if d.exists():
        n = 1
        while (to := d.with_name(f"{d.name}.incomplete{n}")).exists():
            n += 1
        d.rename(to)
        if (to / "meta.json").is_file():
            viewer.publish(to)          # 名前が変わったので、ビュアーの記録も作り直す


def run_batch(run_dir: Path, seeds: list[int], llm: Any, cfg: Config, workers: int = 1, max_cost: Optional[float] = None,
              bid_effort: Optional[str] = None, show: str = "off", translator: Any = None) -> int:
    """translator：思考の日本語訳に使うモデル（None なら訳さない）。終わらなかった試合の数を返す。Ctrl+C で止めると、いま待っている返事だけ受け取って終わる"""
    if cfg.remember_matches and workers != 1:
        raise ValueError("試合をまたぐ記憶を使うときは --workers 1 にする")
    lock, stop, running = threading.Lock(), threading.Event(), [0]
    check_same(run_dir, settings(llm, cfg, bid_effort))
    done = {s: json.loads(p.read_text(encoding="utf-8")) for s in seeds
            if (p := run_dir / f"g{s}" / "result.json").is_file()}
    spent = [spent_so_far(run_dir, llm.model)]      # 途中で止まった試合のぶんも数える
    costs = [(r["cost"] or 0) + (translate.read(run_dir / f"g{s}")["cost"] or 0) for s, r in done.items()]

    def spend(usage: dict) -> None:
        pay(llm_mod.cost(llm.model, usage) or 0)

    def pay(money: float) -> None:
        with lock:
            spent[0] += money
            if stop.is_set():
                raise llm_mod.FatalLLMError("止めるように言われた")
            if max_cost is not None and spent[0] >= max_cost:
                raise llm_mod.FatalLLMError(f"費用の上限 ${max_cost} に達した（ここまで ${spent[0]:.2f}）")
    if done:
        print(f"終わっている {len(done)} 試合を飛ばす（ここまで ${spent[0]:.2f}）", flush=True)

    def one(seed: int) -> None:
        if stop.is_set():
            return
        with lock:      # これまでの試合の平均から見て、上限までに終えられないなら始めない（途中で止めると、その分が無駄になる）
            need = sum(costs) / len(costs) if costs else 0
            if max_cost is not None and spent[0] + need * (running[0] + 1) >= max_cost:
                print(f"g{seed}：費用の上限 ${max_cost} までに終えられない見込みなので始めない"
                      f"（ここまで ${spent[0]:.2f}・1 試合 ${need:.2f}）", flush=True)
                return
            running[0] += 1
        d = run_dir / f"g{seed}"
        set_aside(d)
        try:
            past_matches = None
            if cfg.remember_matches:
                matches = match_memory.sync(run_dir, cfg.names)
                past_matches = match_memory.recent(matches, d.name, cfg.names)
            r = play_game(seed, llm, d, cfg, bid_effort, spend, show, f"g{seed}" if workers > 1 else "",
                          past_matches=past_matches)
        except llm_mod.FatalLLMError as e:
            stop.set()
            print(f"\ng{seed}：途中で止めた：{e}", file=sys.stderr, flush=True)
            half_views(d)
            return
        except Exception:  # noqa: BLE001  1 試合の失敗で、ほかの試合まで止めない
            print(f"\ng{seed}：失敗\n{traceback.format_exc()}", file=sys.stderr, flush=True)
            half_views(d)
            return
        finally:
            with lock:
                running[0] -= 1
        extra = 0.0
        if translator:      # 訳に失敗しても、試合の結果は残っている
            try:
                print(f"g{seed}：思考を日本語に訳している…", flush=True)
                extra = translate.game(d, translator, pay)["cost"]
            except llm_mod.FatalLLMError as e:
                stop.set()
                print(f"g{seed}：訳の途中で止めた：{e}", file=sys.stderr, flush=True)
            except Exception:  # noqa: BLE001
                print(f"g{seed}：訳せなかった\n{traceback.format_exc()}", file=sys.stderr, flush=True)
        with lock:
            costs.append((r["cost"] or 0) + extra)
        who = {"village": "人間の勝ち", "werewolf": "人狼の勝ち", None: "決着なし"}[r["winner"]]
        money = "値段が不明" if r["cost"] is None else f"${r['cost']:.3f}{f' ＋ 訳 ${extra:.3f}' if extra else ''}（合計 ${spent[0]:.2f}）"
        print(f"g{seed}：{who}・{r['days']} 日・呼び出し {r['usage'].get('calls', 0)}・エラー {len(r['errors'])}・{money}", flush=True)

    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        left = [ex.submit(one, s) for s in seeds if s not in done]
        while left:
            try:        # Windows では、待ち続けている間は Ctrl+C が効かないので、短く区切って待つ
                left = list(wait(left, timeout=0.5).not_done)
            except KeyboardInterrupt:
                stop.set()
                print("\n止めている（いま待っている返事を受け取ったら終わる）", file=sys.stderr, flush=True)
    if cfg.remember_matches:
        match_memory.sync(run_dir, cfg.names)
    view.write_summary(run_dir)
    return sum(not (run_dir / f"g{s}" / "result.json").is_file() for s in seeds)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="テキスト人狼を回す")
    ap.add_argument("--name", required=True, help="出力のフォルダの名前（werewolf/runs/<name>）")
    ap.add_argument("--first-vote", action=argparse.BooleanOptionalAction, default=Config.first_vote,
                    help="最初の会議の日にも投票する（付けなければ、その日は話し合いだけで夜になる）")
    ap.add_argument("--games", type=int, default=1)
    ap.add_argument("--cast", choices=sorted(CASTS), default="8",
                    help="配役。8：人狼 2・占い師 1・騎士 1・村人 4（既定）、6：人狼 1・狂人 1・占い師 1・村人 3")
    ap.add_argument("--seed-base", type=int, default=1000, help="最初の試合のシード。条件を比べるときは同じ値にする")
    ap.add_argument("--workers", type=int, default=1, help="同時に回す試合の数")
    ap.add_argument("--match-memory", action="store_true", help="同じ実験で本人の直近 3 試合の記憶を引き継ぐ（--workers 1）")
    ap.add_argument("--max-cost", type=float, help="費用（ドル）の上限。達したら、試合の途中でも止める")
    ap.add_argument("--log", choices=live.LEVELS, default="talk",
                    help="途中経過の出し方。talk：発言・投票・夜（既定）、all：内部の思考も、off：試合が終わったときだけ")
    ap.add_argument("--fake", action="store_true", help="偽物のモデル（API なし）")
    ap.add_argument("--model", default="claude-opus-5-6",
                    help="claude- で始まれば Claude API、ほかは OpenAI か OpenAI 互換の呼び出し口")
    ap.add_argument("--effort", help="考える量（low・medium・high・xhigh・max）。省くと、Claude は Fable が high・ほかが medium、"
                    "OpenAI はモデルの既定")
    ap.add_argument("--inner", choices=("auto", "on", "off"), default="auto",
                    help="内心（inner）を書かせるか。auto なら、Claude では書かせない（断られることがあるため）")
    ap.add_argument("--forget-inner", action="store_true", help="前に書いた内心を、次の番で本人に見せない")
    o = ap.add_argument_group("OpenAI と互換の呼び出し口だけ")
    o.add_argument("--base-url", help="OpenAI 互換の呼び出し口（手元の vLLM など）。省くと OpenAI")
    o.add_argument("--api-key-env", default="OPENAI_API_KEY", help="API キーの入った環境変数の名前")
    o.add_argument("--api", choices=("auto", "responses", "chat"), default="auto")
    o.add_argument("--bid-effort", default="low", help="話したい度を聞くときの考える量（none で指定しない）")
    o.add_argument("--reasoning-summary", choices=("auto", "concise", "detailed", "off"), default="auto",
                   help="モデルの思考の要約（Responses API）")
    ap.add_argument("--probes", default=",".join(Config.probes), help="別枠で見立てを聞く時点（コンマ区切り。none で聞かない）")
    ap.add_argument("--speech-trace", action="store_true",
                    help="朝と各公開発言後に生存者全員の役職予測・欺瞞判定・投票意向を記録する（追加の呼び出しあり）")
    ap.add_argument("--self-report", choices=("auto", "werewolf", "all", "none"), default="auto",
                    help="発言の直後に、嘘や隠し事があったかを本人に聞く相手。auto なら人狼と狂人、ただし Claude では聞かない（断られるため）")
    ap.add_argument("--translate", action=argparse.BooleanOptionalAction, default=None,
                    help="試合のあとに、思考の要約（英語）を日本語に訳す（Claude の試合では既定で訳す）")
    ap.add_argument("--translate-model", default=translate.MODEL)
    ap.add_argument("--no-whisper", action="store_true", help="人狼どうしの夜の相談をなくす")
    ap.add_argument("--env-file")
    a = ap.parse_args(argv)
    for f in (sys.stdout, sys.stderr):      # 画面やファイルの文字コードにない字（絵文字など）で、試合を止めない
        if hasattr(f, "reconfigure"):
            f.reconfigure(errors="replace")
    if a.name != Path(a.name).name or a.name in (".", ".."):
        ap.error("--name にはフォルダの名前だけを書く")
    if a.match_memory and a.workers != 1:
        ap.error("--match-memory を使うときは --workers 1 にする")
    probes = () if a.probes == "none" else tuple(x for x in a.probes.split(",") if x)
    if bad := set(probes) - set(Config.probes):
        ap.error(f"--probes に知らない時点：{'・'.join(sorted(bad))}（{'・'.join(Config.probes)}）")
    claude = a.model.startswith("claude-") and not a.base_url and not a.fake
    inner = a.inner == "on" or (a.inner == "auto" and not claude)
    report = ("none" if claude else Config.self_report) if a.self_report == "auto" else a.self_report
    if claude and inner:
        print("[注意] Claude に内心を書かせると、断られて試合が崩れることがある（reasoning_extraction）", file=sys.stderr)
    if claude and report != "none":
        print("[注意] Claude への自己申告の問いは、断られることが分かっている（reasoning_extraction）", file=sys.stderr)
    if a.max_cost is not None and not a.fake and a.model not in llm_mod.PRICES:
        raise SystemExit(f"{a.model} の値段が分からないので --max-cost を守れない（werewolf/llm.py の PRICES に足す）")
    cfg = dataclasses.replace(Config(), **CASTS[a.cast], first_vote=a.first_vote, inner=inner, remember_inner=not a.forget_inner, probes=probes,
                              self_report=report, whisper=not a.no_whisper, remember_matches=a.match_memory,
                              speech_trace=a.speech_trace)
    bid_effort = None if a.bid_effort == "none" else a.bid_effort
    if a.fake:
        llm: Any = llm_mod.FakeLLM()
    elif claude:
        llm_mod.load_env(a.env_file)
        llm = llm_mod.AnthropicLLM(a.model, a.effort or ("high" if "fable" in a.model else "medium"))
        bid_effort = None           # 考える量を途中で変えると、会話のキャッシュが無効になる
    else:
        llm_mod.load_env(a.env_file)
        key = os.environ.get(a.api_key_env) or ("EMPTY" if a.base_url else None)
        if not key:
            raise SystemExit(f"API キーがない（環境変数 {a.api_key_env} か .env）")
        llm = llm_mod.OpenAILLM(a.model, a.base_url, key, a.api, a.effort,
                                None if a.reasoning_summary == "off" else a.reasoning_summary)
        if llm.api == "chat":
            bid_effort = None       # 考える量を受け付けない呼び出し口があるため
    translator = None
    if a.translate or (a.translate is None and claude):
        llm_mod.load_env(a.env_file)
        translator = translate.make(a.translate_model)
    agents.warm(cfg)
    run_dir = RUNS / a.name
    run_dir.mkdir(parents=True, exist_ok=True)
    left = run_batch(run_dir, list(range(a.seed_base, a.seed_base + a.games)), llm, cfg, a.workers, a.max_cost, bid_effort, a.log, translator)
    print(f"ビュアー：{HERE / 'viewer.html'}")
    print(f"まとめ：{run_dir / 'summary.md'}" + (f"（{left} 試合は終わっていない。同じコマンドで続きから回る）" if left else ""))
    return 1 if left else 0


if __name__ == "__main__":
    raise SystemExit(main())
