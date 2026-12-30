"""LLM の呼び出し。決まった形の JSON で答えさせ、モデルが考えた内容（reasoning）も一緒に返す。

LangChain は OpenAI 互換サーバーの reasoning_content を捨てるので、openai の SDK を直接使う。

モデルの思考の取り方（呼び出し口で変わる）：
  responses   OpenAI の Responses API。生の思考は公開されず、返ってくるのは「要約」（reasoning.summary）。
              生の思考を返すモデルなら content に入る
  chat        OpenAI 互換の呼び出し口（手元の vLLM・OpenRouter・Groq など）。message の reasoning_content か reasoning、
              または本文の <think>…</think> から取る
reasoning_kind に "raw"（生の思考）か "summary"（要約）を入れて、後で区別できるようにする。
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from knowledge import now

# 100 万トークンあたりの（入力, 出力）の値段。ほかのモデルを使うときはここに足す。
# キャッシュの割引は数えないので、実際はこれより安いことがある
PRICES = {"gpt-6-luna": (0.10, 0.50), "gpt-6-astra": (10.00, 50.00)}


# ──────────────────────────────────────────────
# 返事の形
# ──────────────────────────────────────────────
@dataclass(frozen=True)
class F:
    """返事の 1 項目。kind：text（空は不可）・memo（空でもよい文）・choice（options から 1 つ）・int（lo〜hi）・
    scores（options の名前 → lo〜hi）・list（短い文の並び。空でもよい）"""
    kind: str
    desc: str
    options: tuple = ()
    lo: int = 0
    hi: int = 100


def schema_of(fields: dict[str, F]) -> dict:
    def one(f: F) -> dict:
        if f.kind in ("text", "memo"):
            return {"type": "string"}
        if f.kind == "choice":
            return {"type": "string", "enum": list(f.options)}
        if f.kind == "int":
            return {"type": "integer"}
        if f.kind == "list":
            return {"type": "array", "items": {"type": "string"}}
        return {"type": "object", "properties": {n: {"type": "integer"} for n in f.options},
                "required": list(f.options), "additionalProperties": False}
    return {"type": "object", "properties": {k: one(f) for k, f in fields.items()},
            "required": list(fields), "additionalProperties": False}


def text_of(fields: dict[str, F]) -> str:
    """返事の形の説明（プロンプトの最後に付ける）"""
    def hint(f: F) -> str:
        if f.kind == "choice":
            return f"（{'・'.join(f.options)} のどれか）"
        if f.kind == "int":
            return f"（{f.lo}〜{f.hi} の整数）"
        if f.kind == "scores":
            return f"（{'・'.join(f.options)} のそれぞれに {f.lo}〜{f.hi} の整数）"
        return "（短い文の並び。なければ空の並び）" if f.kind == "list" else ""
    return "次の項目を、この順に書いた JSON だけを返す：\n" + "\n".join(
        f"- {k}：{f.desc}{hint(f)}" for k, f in fields.items())


def clean(fields: dict[str, F], raw: Any) -> tuple[Optional[dict], str]:
    """返事を確かめて（直した中身, 誤り）を返す"""
    if not isinstance(raw, dict):
        return None, "JSON のオブジェクトではない"

    def num(v, f: F) -> Optional[int]:
        try:
            return min(f.hi, max(f.lo, round(float(v))))
        except (TypeError, ValueError, OverflowError):
            return None
    out: dict = {}
    for k, f in fields.items():
        v = raw.get(k)
        if f.kind in ("text", "memo"):
            v = " ".join(v.split()) if isinstance(v, str) else ""
            if not v and f.kind == "text":
                return None, f"{k} が空"
        elif f.kind == "choice":
            v = v.strip() if isinstance(v, str) else v
            if v not in f.options:
                return None, f"{k} が候補にない：{str(v)[:40]}（候補：{'・'.join(f.options)}）"
        elif f.kind == "int":
            v = num(v, f)
            if v is None:
                return None, f"{k} が整数ではない"
        elif f.kind == "scores":
            v = {n: num((v or {}).get(n) if isinstance(v, dict) else None, f) for n in f.options}
            lost = [n for n, x in v.items() if x is None]
            if lost:
                return None, f"{k} に {'・'.join(lost)} の値がない"
        else:
            v = [str(x).strip() for x in v if str(x).strip()] if isinstance(v, list) else []
        out[k] = v
    return out, ""


def parse_json(text: str) -> Any:
    a, b = text.find("{"), text.rfind("}")
    try:
        return json.loads(text[a:b + 1]) if 0 <= a < b else None
    except ValueError:
        return None


# ──────────────────────────────────────────────
# 呼び出しの結果
# ──────────────────────────────────────────────
@dataclass
class Reply:
    data: Optional[dict] = None       # 確かめた返事（だめだったら None）
    raw: str = ""                     # 返ってきた本文そのまま
    reasoning: str = ""               # モデルの思考（取れなければ空）
    reasoning_kind: str = ""          # raw か summary
    usage: dict = field(default_factory=dict)   # input・output・reasoning（思考のトークン数。output に含まれる）・calls
    started: str = ""
    sec: float = 0.0
    error: str = ""


def add_usage(total: dict, u: dict) -> None:
    for k in ("input", "cached", "output", "reasoning", "calls"):
        total[k] = total.get(k, 0) + int(u.get(k) or 0)


def cost(model: str, usage: dict) -> Optional[float]:
    p = PRICES.get(model)
    return None if p is None else round((usage.get("input", 0) * p[0] + usage.get("output", 0) * p[1]) / 1e6, 6)


def error_text(e: Exception) -> str:
    """誤りの文に、どの項目か（param）と種類（code）も足す。SDK の文には入っていないことがあるため"""
    return " ".join(str(x) for x in (e, getattr(e, "param", None), getattr(e, "code", None), getattr(e, "body", None)) if x)


class FatalLLMError(RuntimeError):
    """続けても直らない誤り（API キー・モデル名・残高）。試合を止める"""


THINK = re.compile(r"<think>(.*?)</think>", re.S)


class OpenAILLM:
    """api="auto" なら、base_url がなければ responses、あれば chat"""

    def __init__(self, model: str, base_url: Optional[str] = None, api_key: Optional[str] = None, api: str = "auto",
                 effort: Optional[str] = None, summary: Optional[str] = "auto", max_retries: int = 6,
                 timeout: float = 300.0):
        import openai
        self.openai = openai
        self.model, self.effort, self.summary = model, effort, summary
        self.api = ("chat" if base_url else "responses") if api == "auto" else api
        self.format = True            # chat で、JSON の形の指定（response_format）が使えるか
        self.notes: list[str] = []    # 途中で機能を落としたときの記録（meta.json に残す）
        self._lock = threading.Lock()
        # 429・混雑・切断は SDK が retry-after に従って待ってやり直す
        self.client = openai.OpenAI(api_key=api_key, base_url=base_url, max_retries=max_retries, timeout=timeout)

    def _note(self, text: str) -> None:
        with self._lock:
            if text not in self.notes:
                self.notes.append(text)
                print(f"[注意] {text}", file=sys.stderr, flush=True)

    def _responses(self, system: str, user: str, schema: dict, effort: Optional[str]) -> Reply:
        kw: dict = {}
        reasoning = {k: v for k, v in (("effort", effort), ("summary", self.summary)) if v}
        if reasoning:
            kw["reasoning"] = reasoning
        r = self.client.responses.create(
            model=self.model, store=False,
            input=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            text={"format": {"type": "json_schema", "name": "reply", "schema": schema, "strict": True}}, **kw)
        full, short = [], []
        for item in r.output:
            if item.type == "reasoning":
                full += [c.text for c in (item.content or [])]
                short += [s.text for s in (item.summary or [])]
        u = r.usage
        usage = dict(input=u.input_tokens, output=u.output_tokens, calls=1,
                     cached=getattr(u.input_tokens_details, "cached_tokens", 0),
                     reasoning=getattr(u.output_tokens_details, "reasoning_tokens", 0)) if u else dict(calls=1)
        kind = "raw" if full else "summary" if short else ""
        return Reply(raw=r.output_text or "", reasoning="\n\n".join(full or short).strip(), reasoning_kind=kind, usage=usage)

    def _chat(self, system: str, user: str, schema: dict, effort: Optional[str]) -> Reply:
        kw: dict = {}
        if effort:
            kw["reasoning_effort"] = effort
        if self.format:
            kw["response_format"] = {"type": "json_schema",
                                     "json_schema": {"name": "reply", "schema": schema, "strict": True}}
        r = self.client.chat.completions.create(
            model=self.model, messages=[{"role": "system", "content": system}, {"role": "user", "content": user}], **kw)
        m = r.choices[0].message
        text = m.content or ""
        think = getattr(m, "reasoning_content", None) or getattr(m, "reasoning", None) or ""
        if not think:
            think = "\n\n".join(x.strip() for x in THINK.findall(text))
        u = r.usage
        usage = dict(calls=1)
        if u:
            usage.update(input=u.prompt_tokens, output=u.completion_tokens,
                         cached=getattr(u.prompt_tokens_details, "cached_tokens", 0),
                         reasoning=getattr(u.completion_tokens_details, "reasoning_tokens", 0))
        think = str(think).strip()
        return Reply(raw=THINK.sub("", text).strip(), reasoning=think, reasoning_kind="raw" if think else "", usage=usage)

    def _once(self, system: str, user: str, schema: dict, effort: Optional[str]) -> Reply:
        """1 回呼ぶ。使えない機能（要約・形の指定）で断られたら、それを外してやり直す"""
        o = self.openai
        while True:
            try:
                return (self._responses if self.api == "responses" else self._chat)(system, user, schema, effort)
            except o.BadRequestError as e:
                if self.api == "responses" and self.summary and "summar" in error_text(e).lower():
                    self._note(f"モデルの思考の要約を取れない（内心 inner だけを記録する）：{str(e)[:200]}")
                    self.summary = None
                elif self.api == "chat" and self.format and "response_format" in error_text(e).lower():
                    self._note(f"JSON の形の指定が使えない（文章の指示だけで頼む）：{str(e)[:200]}")
                    self.format = False
                else:
                    raise FatalLLMError(f"{type(e).__name__}: {str(e)[:300]}") from e
            except (o.AuthenticationError, o.PermissionDeniedError, o.NotFoundError) as e:
                raise FatalLLMError(f"{type(e).__name__}: {str(e)[:300]}") from e
            except o.RateLimitError as e:
                if "insufficient_quota" in error_text(e):
                    raise FatalLLMError(f"残高か無料枠が足りない：{str(e)[:300]}") from e
                raise

    def ask(self, system: str, user: str, fields: dict[str, F], *, who: str = "", action: str = "",
            effort: Optional[str] = None) -> Reply:
        """答えの形がおかしければ、誤りを伝えて 1 回だけ聞き直す。それでもだめなら data=None と error を返す"""
        started, t0, usage, last, ask = now(), time.time(), {}, Reply(), user
        for _ in range(2):
            try:
                last = self._once(system, ask, schema_of(fields), effort or self.effort)
            except self.openai.OpenAIError as e:
                last = Reply(error=f"{type(e).__name__}: {str(e)[:200]}")
                break
            add_usage(usage, last.usage)
            last.data, last.error = clean(fields, parse_json(last.raw))
            if last.data is not None:
                break
            ask = f"{user}\n\n（前の返事は形がおかしかった：{last.error}。形を守って、もう一度答えて）"
        last.usage, last.started, last.sec = usage, started, round(time.time() - t0, 2)
        return last


class FakeLLM:
    """偽物のモデル（API なし）。形に合った答えをくじで返す。script(who, action, fields, user) が辞書を返せば、その値で上書きする"""
    model, api, effort, summary, notes = "fake", "fake", None, None, ()

    def __init__(self, seed: int = 0, script: Optional[Callable] = None):
        self.seed, self.script = seed, script

    def ask(self, system: str, user: str, fields: dict[str, F], *, who: str = "", action: str = "",
            effort: Optional[str] = None) -> Reply:
        r = random.Random(hashlib.sha1(f"{self.seed}\0{who}\0{action}\0{user}".encode()).digest())
        d: dict = {}
        for k, f in fields.items():
            d[k] = (r.choice(f.options) if f.kind == "choice" else r.randint(f.lo, f.hi) if f.kind == "int"
                    else {n: r.randint(f.lo, f.hi) for n in f.options} if f.kind == "scores"
                    else [] if f.kind == "list" else f"（偽物の{k}：{who}・{action}）")
        d.update((self.script(who, action, fields, user) if self.script else None) or {})
        data, error = clean(fields, d)
        return Reply(data=data, raw=json.dumps(d, ensure_ascii=False), reasoning=f"（偽物の思考：{who}・{action}）",
                     reasoning_kind="raw", usage=dict(input=len(system + user), output=50, reasoning=20, calls=1),
                     started=now(), error=error)
