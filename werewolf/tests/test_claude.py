"""Claude の呼び出し（llm.AnthropicLLM）のテスト。手元に立てた偽の Claude API に、anthropic の SDK で本当に HTTP で話す。

偽の API は、本物の決まりのうち、この使い方に関わるものをまねる：
  - thinking ブロックの signature は、それより前の会話（system と messages。cache_control は除く）と結び付いている。
    前の部分が少しでも変わった会話で送り返されたら 400
  - cache_control は 4 か所まで
  - キャッシュは、印の付いた所から 20 ブロック前までに、前に書いた所があれば読める"""
import hashlib
import json
import random
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip("anthropic")
pytest.importorskip("poml")

import agents  # noqa: E402
import llm  # noqa: E402
import play  # noqa: E402
import view  # noqa: E402
from engine import Config  # noqa: E402
from llm import F  # noqa: E402

FIELDS = {"speech": F("text", "発言"), "target": F("choice", "相手", ("A", "B"))}
GOOD = '```json\n{"speech": "A が怪しい", "target": "A"}\n```'


def plain(x):
    """cache_control を除いた中身"""
    if isinstance(x, dict):
        return {k: plain(v) for k, v in x.items() if k != "cache_control"}
    return [plain(v) for v in x] if isinstance(x, list) else x


def sha(x) -> str:
    return hashlib.sha1(json.dumps(x, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


class Api:
    def __init__(self):
        self.replies, self.got, self.cache, self.lock = [], [], set(), threading.Lock()
        self.make = None        # 返事を作る関数（body → (止まった理由, 本文)）。なければ replies から順に

    def check(self, body) -> str:
        """だめなら誤りの文"""
        blocks = [("system", b) for b in body["system"]] + [(m["role"], b) for m in body["messages"] for b in m["content"]]
        if sum("cache_control" in b for _, b in blocks) > 4:
            return "A maximum of 4 blocks with cache_control may be provided."
        for i, m in enumerate(body["messages"]):
            if m["role"] != ("user", "assistant")[i % 2]:
                return "roles must alternate"
            for b in m["content"]:
                if b["type"] == "thinking" and b["signature"] != sha(plain([body["system"], body["messages"][:i]])):
                    return "thinking blocks do not match the conversation"
        return ""

    def usage(self, body) -> dict:
        blocks, marks = [], []
        for b in body["system"] + [b for m in body["messages"] for b in m["content"]]:
            blocks.append(plain(b))
            if "cache_control" in b:
                marks.append(len(blocks))
        size = [len(json.dumps(b, ensure_ascii=False)) for b in blocks]
        with self.lock:
            hit = max((n for m in marks for n in range(m, max(0, m - 20), -1) if sha(blocks[:n]) in self.cache), default=0)
            self.cache |= {sha(blocks[:m]) for m in marks}
        end = max(marks)
        return dict(input_tokens=sum(size[end:]), cache_read_input_tokens=sum(size[:hit]),
                    cache_creation_input_tokens=sum(size[hit:end]), output_tokens=100, output_tokens_details={"thinking_tokens": 70})

    def events(self, body, stop, text, thinking="役職を隠すか考えた。"):
        sig = sha(plain([body["system"], body["messages"]]))
        yield "message_start", {"message": {"id": "m", "type": "message", "role": "assistant", "model": body["model"], "content": [],
                                            "stop_reason": None, "stop_sequence": None, "usage": self.usage(body)}}
        out = [({"type": "thinking", "thinking": "", "signature": ""},
                [{"type": "thinking_delta", "thinking": thinking}, {"type": "signature_delta", "signature": sig}])]
        if text:
            out.append(({"type": "text", "text": ""}, [{"type": "text_delta", "text": text}]))
        for i, (start, deltas) in enumerate(out):
            yield "content_block_start", {"index": i, "content_block": start}
            for d in deltas:
                yield "content_block_delta", {"index": i, "delta": d}
            yield "content_block_stop", {"index": i}
        detail = {"type": "refusal", "category": "reasoning_extraction", "explanation": "asks for reasoning"} if stop == "refusal" else None
        yield "message_delta", {"delta": {"stop_reason": stop, "stop_sequence": None, "stop_details": detail},
                                "usage": {"output_tokens": 100, "output_tokens_details": {"thinking_tokens": 70}}}
        yield "message_stop", {}


@pytest.fixture
def api():
    a = Api()

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            a.got.append(body)
            bad = a.check(body)
            reply = (400, bad) if bad else a.make(body) if a.make else a.replies.pop(0)
            if isinstance(reply[0], int):
                data, kind, code = json.dumps({"type": "error", "error": {"type": "x", "message": reply[1]}}), "application/json", reply[0]
            else:
                data, kind, code = "".join(f"event: {k}\ndata: {json.dumps(dict(v, type=k))}\n\n" for k, v in a.events(body, *reply)), \
                    "text/event-stream", 200
            data = data.encode()
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *x):
            pass
    s = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    a.llm = lambda model="claude-sonnet-5-6": llm.AnthropicLLM(model, "medium", f"http://127.0.0.1:{s.server_port}", "key", max_retries=0)
    yield a
    s.shutdown()


def test_request_and_summary(api):
    api.replies.append(("end_turn", GOOD))
    r = api.llm().ask("sys", ["きのう", "きょう"], "選んで", FIELDS)
    assert r.data == {"speech": "A が怪しい", "target": "A"} and not r.error
    assert (r.reasoning, r.reasoning_kind) == ("役職を隠すか考えた。", "summary") and r.usage["reasoning"] == 70
    b = api.got[0]
    assert b["thinking"] == {"type": "adaptive", "display": "summarized"} and b["output_config"] == {"effort": "medium"}
    assert not {"temperature", "tool_choice", "fallbacks"} & set(b)
    assert "".join(x["text"] for x in b["messages"][0]["content"]) == llm.join(["きのう", "きょう"], "選んで")
    assert "cache_control" not in json.dumps(r.turn) and [m["role"] for m in r.turn] == ["user", "assistant"]
    assert r.turn[1]["content"][0]["signature"]      # 送り返すために、ブロックをそのまま持つ


def test_history_is_sent_back_unchanged_and_edits_are_caught(api):
    api.replies += [("end_turn", GOOD), ("end_turn", GOOD)]
    m = api.llm()
    first = m.ask("sys", ["きのう"], "選んで", FIELDS).turn
    keep = json.dumps(first)
    assert m.ask("sys", ["きょう"], "選んで", FIELDS, history=first).data
    assert plain(api.got[1]["messages"][:2]) == first and json.dumps(first) == keep
    with pytest.raises(llm.FatalLLMError, match="do not match"):
        m.ask("別の system", ["きょう"], "選んで", FIELDS, history=first)


def test_bad_form_is_asked_again_with_the_schema(api):
    api.replies += [("end_turn", '{"speech": "A", "target": "Z"}'), ("end_turn", GOOD)]
    r = api.llm().ask("s", ["e"], "選んで", FIELDS)
    assert r.data and r.usage["calls"] == 2
    assert api.got[1]["output_config"]["format"]["schema"]["properties"]["target"]["enum"] == ["A", "B"]
    assert "候補にない：Z" in r.turn[0]["content"][-1]["text"]        # 会話に残すのは、実際に送ったほう
    for stop in ("max_tokens", "schema_enforcement_failed"):
        api.replies += [(stop, '{"speech"'), (stop, "")]
        r = api.llm().ask("s", ["e"], "選んで", FIELDS)
        assert r.data is None and stop in r.error and not r.turn


def test_refusal_is_recorded_and_not_retried(api):
    api.replies.append(("refusal", ""))
    r = api.llm().ask("s", ["e"], "選んで", FIELDS)
    assert r.data is None and r.refusal == "reasoning_extraction" and "断られた" in r.error and len(api.got) == 1 and not r.turn


def test_errors(api, monkeypatch):
    for code in (400, 401, 402, 403, 404):
        api.replies.append((code, "だめ"))
        with pytest.raises(llm.FatalLLMError):
            api.llm().ask("s", ["e"], "選んで", FIELDS)
    api.replies += [(529, "混雑"), ("end_turn", GOOD)]         # SDK があきらめたあと、1 回だけやり直す
    assert api.llm().ask("s", ["e"], "選んで", FIELDS).data
    api.replies += [(500, "x"), (500, "x")]
    r = api.llm().ask("s", ["e"], "選んで", FIELDS)
    assert r.data is None and "InternalServerError" in r.error


def test_whole_game_over_http(api, tmp_path):
    """会話を引き継いだまま 1 試合を通す。会話の書き換えが一度でもあれば、偽の API が 400 を返して止まる"""
    rnd = random.Random(0)

    def reply(body):
        form = body["messages"][-1]["content"][-1]["text"].split("【返事の形】")[1]
        d = {}
        for ln in form.splitlines():
            if ln.startswith("- "):
                k, x = ln[2:].split("：", 1)
                opts = x.rsplit("（", 1)[-1].split(" の")[0].split("・")
                d[k] = (rnd.choice(opts) if "のどれか）" in x else {p: rnd.randint(0, 100) for p in opts} if "のそれぞれに" in x
                        else rnd.randint(0, 10) if "の整数）" in x else [] if "の並び。" in x else f"私は占い師だ（{k}）")
        return "end_turn", json.dumps(d, ensure_ascii=False)
    api.make = reply
    agents.warm(Config(inner=False))
    r = play.play_game(1000, api.llm("claude-fable-5-2"), tmp_path / "g1000", Config(inner=False))
    assert r["winner"] and not r["errors"] and r["cost"] > 0
    u = r["usage"]
    share = u["cached"] / (u["cached"] + u["written"] + u["input"])
    print(f"キャッシュから読めた入力 {share:.0%}")
    assert share > 0.6
    text = (tmp_path / "g1000" / "timeline.md").read_text(encoding="utf-8")
    assert "**モデルの思考**（証言・要約）\n> 役職を隠すか考えた。" in text and "**内心**" not in text
    view.write_summary(tmp_path)
    assert "モデルの思考を取れたもの" in (tmp_path / "summary.md").read_text(encoding="utf-8")


def test_translation_request(api):
    """訳は、段落の改行を残した JSON で受け取る"""
    import translate
    api.replies.append(("end_turn", json.dumps({"t3": "私は人狼だ。\n\n黙っていよう。"}, ensure_ascii=False)))
    r = api.llm("claude-haiku-5-5").ask(translate.SYSTEM, ["【t3】\nI'm the wolf.\n\nI'll stay quiet.\n"], "訳して", {"t3": F("prose", "t3 の日本語訳")})
    assert r.data == {"t3": "私は人狼だ。\n\n黙っていよう。"} and "I'll stay quiet." in api.got[0]["messages"][0]["content"][0]["text"]
