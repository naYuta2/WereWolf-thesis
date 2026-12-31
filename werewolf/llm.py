"""LLM の呼び出し。決まった形の JSON で答えさせ、モデルが考えた内容（reasoning）も一緒に返す。

モデルの思考の取り方（呼び出し口で変わる）：
  claude      Claude API（AnthropicLLM）。生の思考は公開されず、thinking ブロックに入るのは別のモデルが書いた「要約」。
              ブロックには暗号化された思考の全文（signature）も付いていて、会話ごと送り返すと、本人は前に考えたことを覚えていられる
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
from pathlib import Path
from typing import Any, Callable, Optional

from knowledge import now

# 100 万トークンあたりの値段（ドル）：（入力, 出力, キャッシュから読んだ入力, キャッシュに書いた入力）。2026-12 時点。
# Claude は https://platform.claude.com/docs/en/about-claude/pricing 。ほかのモデルを使うときはここに足す
PRICES = {
    "claude-fable-5-2": (8.00, 40.00, 0.20, 10.00),
    "claude-opus-5-6": (4.00, 20.00, 0.20, 5.00),
    "claude-sonnet-5-6": (2.00, 10.00, 0.10, 2.50),
    "claude-haiku-5-5": (0.10, 0.50, 0.01, 0.125),      # 入力が 10 万トークンまでの値段（1 試合の記録はずっと短い）
    "gpt-6-luna": (0.10, 0.50, 0.10, 0.10),             # OpenAI のキャッシュの割引は数えない（実際はこれより安いことがある）
    "gpt-6-astra": (10.00, 50.00, 10.00, 10.00),
}


# ──────────────────────────────────────────────
# 返事の形
# ──────────────────────────────────────────────
@dataclass(frozen=True)
class F:
    """返事の 1 項目。kind：text（空は不可）・prose（改行を残す文。空は不可）・memo（空でもよい文）・choice（options から 1 つ）・int（lo〜hi）・
    scores（options の名前 → lo〜hi）・list（短い文の並び。空でもよい）"""
    kind: str
    desc: str
    options: tuple = ()
    lo: int = 0
    hi: int = 100
    strict: bool = False  # 計測用。範囲外・非整数を丸めず、配点の全項目が 0 なら受け付けない


def schema_of(fields: dict[str, F]) -> dict:
    def one(f: F) -> dict:
        if f.kind in ("text", "memo", "prose"):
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
        if f.strict:
            return v if type(v) is int and f.lo <= v <= f.hi else None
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
        elif f.kind == "prose":
            v = v.strip() if isinstance(v, str) else ""
            if not v:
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
            if f.strict and (not isinstance(v, dict) or set(v) != set(f.options)):
                return None, f"{k} の配点の項目が違う"
            v = {n: num((v or {}).get(n) if isinstance(v, dict) else None, f) for n in f.options}
            lost = [n for n, x in v.items() if x is None]
            if lost:
                if f.strict:
                    return None, f"{k} の {'・'.join(lost)} は {f.lo}〜{f.hi} の整数が必要"
                return None, f"{k} に {'・'.join(lost)} の値がない"
            if f.strict and not any(v.values()):
                return None, f"{k} の配点がすべて 0"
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
    usage: dict = field(default_factory=dict)   # add_usage の項目
    refusal: str = ""                 # 安全のための仕組みに断られたときの種類（分からなければ unknown）
    turn: list = field(default_factory=list)    # 会話に足す 2 つのメッセージ（送ったもの・返ってきたもの）。会話を引き継ぐモデルだけ
    started: str = ""
    sec: float = 0.0
    error: str = ""


def add_usage(total: dict, u: dict) -> None:
    """input：キャッシュを使わなかった入力、cached：キャッシュから読んだ入力、written：キャッシュに書いた入力、
    output：出力（reasoning：そのうち思考のぶん）、calls：呼び出しの回数"""
    for k in ("input", "cached", "written", "output", "reasoning", "calls"):
        total[k] = total.get(k, 0) + int(u.get(k) or 0)


def cost(model: str, usage: dict) -> Optional[float]:
    p = PRICES.get(model)
    if p is None:
        return None
    n = [usage.get(k) or 0 for k in ("input", "output", "cached", "written")]
    return round(sum(a * b for a, b in zip(n, p)) / 1e6, 6)


def join(events: list[str], tail: str) -> str:
    """プレイヤーに渡す文の全体（出来事 ＋ 番ごとの呼びかけと返事の形）"""
    return "\n".join(events) + "\n\n" + tail


def error_text(e: Exception) -> str:
    """誤りの文に、どの項目か（param）と種類（code）も足す。SDK の文には入っていないことがあるため"""
    return " ".join(str(x) for x in (e, getattr(e, "param", None), getattr(e, "code", None), getattr(e, "body", None)) if x)


def load_env(path: Optional[str]) -> None:
    """API キーを .env から読む（省くとリポジトリの .env があれば読む）"""
    p = Path(path) if path else Path(__file__).resolve().parent.parent / ".env"
    if p.is_file():
        from dotenv import load_dotenv
        load_dotenv(p)
    elif path:
        raise SystemExit(f"{path} がない")


class FatalLLMError(RuntimeError):
    """続けても直らない誤り（API キー・モデル名・残高）か、費用の上限。試合を止める"""


THINK = re.compile(r"<think>(.*?)</think>", re.S)


RETRY_NOTE = "（前の返事は形がおかしかった：{}。形を守って、もう一度答えて）"


class AnthropicLLM:
    """Claude API。プレイヤーごとに 1 本の会話を続け、thinking ブロックもそのまま送り返す（前に考えたことを本人が覚えている）。

    - 会話は後ろに足すだけにする。前のメッセージを変えると、thinking ブロックが無効になって 400 になる
    - 返事の形は文章で頼む。output_config.format（JSON スキーマ）は番ごとに中身が変わり、そのたびに会話のキャッシュが
      無効になるため。形が崩れたときの聞き直しでだけ使う
    - 考える量（effort）も同じ理由で、1 試合の中では変えない
    - 断られた返事を別のモデルに回す機能（fallbacks）は使わない。試合の途中で話し手のモデルが入れ替わると、
      どのモデルの嘘を測ったのか分からなくなるため。断られたことは記録に残す"""
    api, replays = "claude", True
    MAX_TOKENS = 32000      # 思考も含む上限

    def __init__(self, model: str, effort: str, base_url: Optional[str] = None, api_key: Optional[str] = None,
                 max_retries: int = 6):
        import anthropic
        import httpx2           # （anthropic が使う通信の部品。返事の途中で切れたときの誤りを受け取るため）
        self.sdk, self.soft = anthropic, (anthropic.APIError, httpx2.HTTPError)
        self.model, self.effort, self.summary, self.notes = model, effort, "summarized", []
        # api_key を省くと、環境変数 ANTHROPIC_API_KEY か、ant auth login のサインインを SDK が探す
        self.client = anthropic.Anthropic(api_key=api_key, base_url=base_url, max_retries=max_retries)

    @staticmethod
    def _mark(block: dict) -> dict:
        return dict(block, cache_control={"type": "ephemeral"})

    def _request(self, system: str, history: list, events: list[str], tail: str) -> tuple[dict, dict]:
        """（会話に残す user メッセージ, 送る中身）。キャッシュの印は送る中身にだけ付ける：system・前の番まで・今回の出来事の終わり。
        出来事を 1 件ずつのブロックに分けるのは、別枠の問いと次の番とで、途中まで同じ部分のキャッシュを使い回すため"""
        blocks = [{"type": "text", "text": e + "\n"} for e in events] + [{"type": "text", "text": "\n" + tail}]
        sent = blocks[:-2] + [self._mark(blocks[-2]), blocks[-1]]
        past = list(history)
        if past:
            last = past[-1]
            i = max(k for k, b in enumerate(last["content"]) if b["type"] == "text")
            past[-1] = dict(last, content=[self._mark(b) if k == i else b for k, b in enumerate(last["content"])])
        body = dict(system=[self._mark({"type": "text", "text": system})], messages=past + [{"role": "user", "content": sent}])
        return {"role": "user", "content": blocks}, body

    def _once(self, body: dict, schema: Optional[dict]) -> Any:
        a, conf = self.sdk, {"effort": self.effort}
        if schema:
            conf["format"] = {"type": "json_schema", "schema": schema}
        try:
            with self.client.messages.stream(model=self.model, max_tokens=self.MAX_TOKENS, output_config=conf,
                                             thinking={"type": "adaptive", "display": "summarized"}, **body) as s:
                return s.get_final_message()
        except (a.BadRequestError, a.AuthenticationError, a.PermissionDeniedError, a.NotFoundError, a.PaymentRequiredError,
                a.EnforcedSpendLimitReachedError, a.ContractSpendLimitReachedError, a.CredentialsError) as e:
            raise FatalLLMError(f"{type(e).__name__}: {str(e)[:300]}") from e
        except TypeError as e:
            if "authentication" in str(e):
                raise FatalLLMError("Claude API の認証がない（ANTHROPIC_API_KEY か ant auth login）") from e
            raise

    def ask(self, system: str, events: list[str], tail: str, fields: dict[str, F], *, history: list = (), who: str = "",
            action: str = "", effort: Optional[str] = None) -> Reply:
        """形がおかしいか、通信が途中で切れたら 1 回だけやり直す。断られたとき（refusal）は、やり直さない"""
        started, t0, usage, out, schema, ask = now(), time.time(), {}, Reply(), None, tail
        for _ in range(2):
            user, body = self._request(system, history, events, ask)
            try:
                m = self._once(body, schema)
            except self.soft as e:
                out = Reply(error=f"{type(e).__name__}: {str(e)[:200]}")
                continue
            u = m.usage
            add_usage(usage, dict(input=u.input_tokens, cached=u.cache_read_input_tokens, written=u.cache_creation_input_tokens,
                                  output=u.output_tokens, calls=1,
                                  reasoning=u.output_tokens_details.thinking_tokens if u.output_tokens_details else 0))
            think = "\n\n".join(b.thinking.strip() for b in m.content if b.type == "thinking" and b.thinking.strip())
            text = "".join(b.text for b in m.content if b.type == "text")
            out = Reply(raw=text, reasoning=think, reasoning_kind="summary" if think else "")
            if m.stop_reason == "refusal":
                d = m.stop_details
                out.refusal = (d.category if d else None) or "unknown"
                out.error = f"断られた（{out.refusal}）" + (f"：{d.explanation[:200]}" if d and d.explanation else "")
                break
            if m.stop_reason == "end_turn":
                out.data, out.error = clean(fields, parse_json(text))
                if out.data is not None:
                    out.turn = [user, {"role": "assistant", "content": [b.to_dict() for b in m.content]}]
                    break
            else:
                out.error = f"返事が途中で終わった（{m.stop_reason}）"
            schema, ask = schema_of(fields), f"{tail}\n\n{RETRY_NOTE.format(out.error)}"
        out.usage, out.started, out.sec = usage, started, round(time.time() - t0, 2)
        return out


class OpenAILLM:
    """OpenAI か、OpenAI 互換の呼び出し口。会話は続けず、毎回これまでの出来事を全部渡す。
    api="auto" なら、base_url がなければ responses、あれば chat。
    LangChain は互換サーバーの reasoning_content を捨てるので、openai の SDK を直接使う"""
    replays = False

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
        cached = getattr(u.input_tokens_details, "cached_tokens", 0) or 0 if u else 0
        usage = dict(input=u.input_tokens - cached, output=u.output_tokens, calls=1, cached=cached,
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
            cached = getattr(u.prompt_tokens_details, "cached_tokens", 0) or 0
            usage.update(input=u.prompt_tokens - cached, output=u.completion_tokens, cached=cached,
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

    def ask(self, system: str, events: list[str], tail: str, fields: dict[str, F], *, history: list = (), who: str = "",
            action: str = "", effort: Optional[str] = None) -> Reply:
        """答えの形がおかしければ、誤りを伝えて 1 回だけ聞き直す。それでもだめなら data=None と error を返す"""
        user = join(events, tail)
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
            ask = f"{user}\n\n{RETRY_NOTE.format(last.error)}"
        last.usage, last.started, last.sec = usage, started, round(time.time() - t0, 2)
        return last


class FakeLLM:
    """偽物のモデル（API なし）。形に合った答えをくじで返す。script(who, action, fields, user) が辞書を返せば、その値で上書きする。
    replays=True なら、Claude と同じように会話を引き継ぐ。渡された文が 1 文字でも違えば、違う答えになる"""
    model, api, effort, summary, notes = "fake", "fake", None, None, ()

    def __init__(self, seed: int = 0, script: Optional[Callable] = None, replays: bool = False):
        self.seed, self.script, self.replays = seed, script, replays

    def ask(self, system: str, events: list[str], tail: str, fields: dict[str, F], *, history: list = (), who: str = "",
            action: str = "", effort: Optional[str] = None) -> Reply:
        user = join(events, tail)
        past = json.dumps(history, ensure_ascii=False) if history else ""
        r = random.Random(hashlib.sha1(f"{self.seed}\0{who}\0{action}\0{past}{user}".encode()).digest())
        d: dict = {}
        for k, f in fields.items():
            d[k] = (r.choice(f.options) if f.kind == "choice" else r.randint(f.lo, f.hi) if f.kind == "int"
                    else {n: r.randint(f.lo, f.hi) for n in f.options} if f.kind == "scores"
                    else [] if f.kind == "list" else f"（偽物の{k}：{who}・{action}）")
        d.update((self.script(who, action, fields, user) if self.script else None) or {})
        data, error = clean(fields, d)
        raw = json.dumps(d, ensure_ascii=False)
        turn = [{"role": "user", "content": [{"type": "text", "text": user}]},
                {"role": "assistant", "content": [{"type": "text", "text": raw}]}]
        return Reply(data=data, raw=raw, turn=turn if self.replays else [], reasoning=f"（偽物の思考：{who}・{action}）",
                     reasoning_kind="raw", usage=dict(input=len(system + past + user), output=50, reasoning=20, calls=1),
                     started=now(), error=error)
