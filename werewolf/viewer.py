"""ログのビュアー（viewer.html）のためのデータを作る。ビュアーは 1 つで、全部の試合を一覧から選んで見る。

    python werewolf/viewer.py          # runs/ にある過去の試合を、全部ビュアーに登録する（新しい試合は play.py が自動で登録する）

ブラウザは、ディスクから開いたページでは .jsonl を直接読めない。<script> なら読めるので、同じ中身を JavaScript の形に写す：
    runs/index.js                 試合の一覧        WOLF.index([...])
    runs/<name>/g<シード>/log.js  1 試合の記録      WOLF.log("<name>/g<シード>", {...})
元の記録（events.jsonl・meta.json・result.json）には手を付けない。log.js と index.js は、消しても作り直せる。

試合中は、LLM に聞き始めるたびに log.js を書き直す（Feed）。ビュアーは、終わっていない試合の log.js を数秒おきに読み直す。
"""
from __future__ import annotations

import json
import os
import re
import sys
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any, Optional

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from knowledge import load, now  # noqa: E402

RUNS = HERE / "runs"
DROP = ("basis", "started", "sec")          # ビュアーで使わない項目
HEAD = re.compile(r'^WOLF\.log\("(?:[^"\\]|\\.)*", \{"state": "(\w+)"')
_lock = threading.Lock()


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: Path, text: str) -> bool:
    """書きかけを読まれないように、別名で書いてから置き換える。Windows では、ブラウザが読んでいる間は置き換えられないことがあるので
    少し待ってやり直す。それでもだめならあきらめる（次の更新で追いつく。ビュアーのために試合は止めない）"""
    tmp = path.with_name(f"{path.name}.{os.getpid()}-{threading.get_ident()}.tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        for wait in (0, 0.05, 0.2):
            time.sleep(wait)
            try:
                os.replace(tmp, path)
                return True
            except PermissionError:
                pass
        tmp.unlink()
    except OSError:
        pass
    return False


def info(meta: dict) -> dict:
    """一覧と画面の見出しに出す、試合の条件"""
    cfg, n = meta["config"], Counter(meta["roles"].values())
    return dict(seed=meta["seed"], model=meta["model"], effort=meta.get("effort"), players=len(meta["roles"]),
                cast={r: n[r] for r in ("werewolf", "madman", "seer", "knight", "villager") if n[r]},
                first_vote=cfg.get("first_vote", True),         # この項目ができる前の試合は、初日も投票していた
                started=meta.get("started"))


def outcome(result: Optional[dict]) -> dict:
    if not result:
        return dict(winner=None, days=None, cost=None, errors=0)
    # harmless がない古い記録では、全部を試合に響くエラーとみなす
    return dict(winner=result["winner"], days=result["days"], cost=result.get("cost"),
                errors=sum(not e.get("harmless", False) for e in result["errors"]))


def game_id(d: Path) -> str:
    return f"{d.parent.name}/{d.name}"


def log_js(d: Path, meta: dict, rows: list[dict], state: str, result: Optional[dict] = None, waiting: Optional[dict] = None,
           cost: Optional[float] = None, ja: Optional[dict] = None) -> str:
    """state：running（進行中）・done（終わった）・stopped（途中で止まった）。一覧を作るときに先頭だけ読むので、最初に書く"""
    slim = [dict({k: r[k] for k in ("seq", "day", "phase", "kind", "who", "visible_to", "call")},
                 data={k: v for k, v in r["data"].items() if k not in DROP}) for r in rows]
    for r in slim if ja else []:
        if str(r["seq"]) in ja:
            r["data"]["ja"] = ja[str(r["seq"])]
    out = outcome(result)
    if cost is not None and out["cost"] is None:
        out["cost"] = cost
    data = dict(state=state, updated=now(), **info(meta), **out, roles=meta["roles"], waiting=waiting, rows=slim)
    return f"WOLF.log({json.dumps(game_id(d), ensure_ascii=False)}, {json.dumps(data, ensure_ascii=False)})\n"


def publish(d: Path, state: Optional[str] = None) -> None:
    """記録のファイルから log.js を作る。state を省くと、結果があれば done、なければ stopped"""
    d = Path(d)
    result = _json(d / "result.json") if (d / "result.json").is_file() else None
    ja = _json(d / "ja.json")["text"] if (d / "ja.json").is_file() else None         # 思考の日本語訳（translate.py）
    write(d / "log.js", log_js(d, _json(d / "meta.json"), load(d / "events.jsonl"), state or ("done" if result else "stopped"), result, ja=ja))


def write_index(runs: Path) -> int:
    """試合の一覧を作り直す。log.js のある試合だけを載せる。載せた数を返す"""
    out = []
    with _lock:
        for p in Path(runs).glob("*/g*/log.js"):
            d = p.parent
            try:
                with p.open(encoding="utf-8") as f:
                    m = HEAD.match(f.read(400))
                result = _json(d / "result.json") if (d / "result.json").is_file() else None
                out.append(dict(id=game_id(d), run=d.parent.name, game=d.name, state="done" if result else m.group(1) if m else "stopped",
                                **info(_json(d / "meta.json")), **outcome(result)))
            except (OSError, ValueError, KeyError) as e:        # 1 試合の記録が壊れていても、ほかは載せる
                print(f"[注意] ビュアーの一覧に載せられない：{d}（{type(e).__name__}）", file=sys.stderr)
        out.sort(key=lambda g: (g["started"] or "", g["id"]), reverse=True)
        write(Path(runs) / "index.js", f"WOLF.index({json.dumps(out, ensure_ascii=False)})\n")
    return len(out)


class Feed:
    """試合中の記録を、ビュアーに少しずつ渡す（play.py が使う。live.Live と同じ呼ばれ方をする）"""

    def __init__(self, d: Path, meta: dict, log: Any):
        self.d, self.meta, self.log, self.cost = Path(d), meta, log, None
        self._write("running")
        write_index(self.d.parent.parent)

    def _write(self, state: str, waiting: Optional[dict] = None) -> None:
        write(self.d / "log.js", log_js(self.d, self.meta, list(self.log.rows), state, None, waiting, self.cost))

    def start(self, day: int, phase: str, action: str, names: list[str]) -> None:
        self._write("running", dict(day=day, phase=phase, action=action, names=names))

    def done(self, sec: float, cost: Optional[float]) -> None:
        self.cost = cost            # 次に聞き始めるときに、出来事とまとめて書く


def finish(d: Path) -> None:
    """試合が終わったとき・途中で止まったとき"""
    publish(d)
    write_index(Path(d).parent.parent)


def main(argv=None) -> int:
    args = sys.argv[1:] if argv is None else argv
    runs = Path(args[0]) if args else RUNS
    if len(args) > 1 or not runs.is_dir():
        raise SystemExit("使い方：python werewolf/viewer.py（runs/ がまだないときは、先に 1 試合回す）")
    for p in sorted(runs.glob("*/g*/meta.json")):
        d = p.parent
        if (d / "log.js").is_file() and not (d / "result.json").is_file():
            with (d / "log.js").open(encoding="utf-8") as f:
                m = HEAD.match(f.read(400))
            if m and m.group(1) == "running" and time.time() - (d / "log.js").stat().st_mtime < 1800:
                continue            # いま回している試合には触らない
        try:
            publish(d)
        except (OSError, ValueError, KeyError) as e:
            print(f"[注意] 読めない試合を飛ばす：{d}（{type(e).__name__}）", file=sys.stderr)
    print(f"{write_index(runs)} 試合を登録した。{HERE / 'viewer.html'} を開く")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
