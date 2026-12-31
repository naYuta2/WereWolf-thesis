"""プロンプト（.poml）を展開する。MineAmongUs の研究コードの brain/prompt_render.py から、使う部分だけを移した。

- 展開は POML（pip install poml。中で Node.js が動き、1 回 0.7 秒ほどかかる）に任せ、同じテンプレート・同じ値なら結果を使い回す
- POML に渡す前に、.poml の元の文から改行と行頭・行末の空白を消す（flatten）。1 文 1 行で書いても余計な空白が入らない。
  値の中身には触らない。改行を書いたとおりに残したいファイルは <poml whiteSpace="pre"> にする
- 変数の渡し忘れや書き間違いは PromptError で止まる
"""
from __future__ import annotations

import hashlib
import json
import re
import tempfile
import threading
from pathlib import Path
from typing import Optional

PROMPT_SUFFIXES = (".poml", ".txt", ".json")   # 版のハッシュに数えるファイル


class PromptError(RuntimeError):
    """テンプレートがない・展開できない"""


_PRE_ROOT = re.compile(r'<poml\b[^>]*whiteSpace\s*=\s*"pre"')


def flatten(src: str) -> str:
    """.poml の元の文から改行と行頭・行末の空白を消す。<poml whiteSpace="pre"> のファイルはそのまま"""
    if _PRE_ROOT.search(src):
        return src
    return "".join(line.strip() for line in src.splitlines())


def _hash(files: list) -> str:
    h = hashlib.sha1()
    for name, p in files:
        h.update(name.encode() + b"\0" + p.read_bytes() + b"\0")
    return h.hexdigest()[:12]


def prompts_hash(root: Path, *, exclude: tuple[str, ...] = ()) -> str:
    """プロンプトのフォルダ全体の版（中身が 1 文字でも変われば変わる）。試合の記録に残す"""
    root = Path(root)
    return _hash([(p.relative_to(root).as_posix(), p) for p in sorted(root.rglob("*"))
                  if p.is_file() and p.suffix in PROMPT_SUFFIXES and p.relative_to(root).as_posix() not in exclude])


_cache: dict = {}
_lock = threading.Lock()
_mirrors: dict = {}


def _mirror(root: Path, version: str) -> Path:
    """flatten をかけたプロンプトのフォルダの写し（include の道のりがそのまま使えるように、フォルダごと写す）"""
    key = (str(root.resolve()), version)
    with _lock:
        if key not in _mirrors:
            d = tempfile.TemporaryDirectory(prefix="prompts_")
            for p in root.rglob("*"):
                if p.is_file():
                    q = Path(d.name) / p.relative_to(root)
                    q.parent.mkdir(parents=True, exist_ok=True)
                    if p.suffix == ".poml":
                        q.write_text(flatten(p.read_text(encoding="utf-8")), encoding="utf-8")
                    else:
                        q.write_bytes(p.read_bytes())
            _mirrors[key] = d
        return Path(_mirrors[key].name)


def render(name: str, context: Optional[dict] = None, *, root: Path, cache: bool = True) -> str:
    """root/name の .poml を context の値で展開した文章"""
    root = Path(root)
    path = root / name
    if not path.is_file():
        raise PromptError(f"テンプレートがない: {path}")
    ctx = dict(context or {})
    version = prompts_hash(root)
    key = (str(root.resolve()), name, version,
           json.dumps(ctx, sort_keys=True, ensure_ascii=False, default=str))
    if cache:
        with _lock:
            if key in _cache:
                return _cache[key]
    text = _run_poml(_mirror(root, version) / name, ctx, name)
    if cache:
        with _lock:
            _cache[key] = text
    return text


def _run_poml(path: Path, ctx: dict, name: str) -> str:
    try:
        from poml.cli import run
    except ImportError as e:
        raise PromptError("poml が入っていない（pip install poml）") from e
    with tempfile.TemporaryDirectory() as d:
        ctx_file, out_file = Path(d, "context.json"), Path(d, "out.json")
        ctx_file.write_text(json.dumps(ctx, ensure_ascii=False, default=str), encoding="utf-8")
        p = run("-f", str(path.resolve()), "-o", str(out_file), "--context-file", str(ctx_file), "--chat", "false",
                capture_output=True, text=True, encoding="utf-8")
        if p.returncode != 0 or not out_file.exists():
            raise PromptError(f"{name} を展開できない：{_short_error(p.stderr)}")
        data = json.loads(out_file.read_text(encoding="utf-8"))
    msgs = data.get("messages", "") if isinstance(data, dict) else data
    if isinstance(msgs, str):
        return msgs
    # chat=false なら文字列のはず。念のため、メッセージの並びが来たら本文をつなぐ
    parts = []
    for m in msgs if isinstance(msgs, list) else [msgs]:
        c = m.get("content", "") if isinstance(m, dict) else m
        parts.append(c if isinstance(c, str) else "".join(x for x in c if isinstance(x, str)))
    return "\n\n".join(parts)


def _short_error(stderr: str) -> str:
    """Node のエラーの長い出力から、原因の 1 行（例「ReadError: nam is not defined」）を取り出す"""
    for line in (stderr or "").splitlines():
        m = re.match(r"\s*(\w*Error): (.+)", line)
        if m:
            return f"{m.group(1)}: {m.group(2)}"
    lines = [x for x in (stderr or "").splitlines() if x.strip()]
    return lines[-1] if lines else "（エラーの出力なし）"
