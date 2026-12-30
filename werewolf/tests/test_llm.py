"""モデルの呼び出し（llm.py）のテスト。手元に立てた偽のサーバーに、openai の SDK で本当に HTTP で話す"""
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip("openai")

import llm  # noqa: E402
from llm import F  # noqa: E402

FIELDS = {"inner": F("text", "考え"), "target": F("choice", "相手", ("A", "B"))}
GOOD = json.dumps({"inner": "A が怪しい", "target": "A"}, ensure_ascii=False)
ASK = ("s", ["昨日"], "u", FIELDS)


@pytest.fixture
def server():
    """replies に入れた (状態, 本文) を順に返し、受け取った中身を got に残す"""
    replies, got = [], []

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            got.append((self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
            code, body = replies.pop(0)
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):
            pass
    s = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield replies, got, f"http://127.0.0.1:{s.server_port}/v1"
    s.shutdown()


def responses(text, summary=(), content=None):
    item = {"type": "reasoning", "id": "rs_1", "summary": [{"type": "summary_text", "text": t} for t in summary]}
    if content:
        item["content"] = [{"type": "reasoning_text", "text": t} for t in content]
    return {"id": "r", "object": "response", "created_at": 0, "model": "m", "status": "completed", "parallel_tool_calls": True,
            "tool_choice": "auto", "tools": [],
            "output": [item, {"type": "message", "id": "m1", "role": "assistant", "status": "completed",
                              "content": [{"type": "output_text", "text": text, "annotations": []}]}],
            "usage": {"input_tokens": 100, "output_tokens": 30, "total_tokens": 130,
                      "input_tokens_details": {"cached_tokens": 40}, "output_tokens_details": {"reasoning_tokens": 20}}}


def chat(text, **message):
    return {"id": "c", "object": "chat.completion", "created": 0, "model": "m",
            "choices": [{"index": 0, "finish_reason": "stop", "message": dict({"role": "assistant", "content": text}, **message)}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 30, "total_tokens": 130}}


def make(url, api, **kw):
    return llm.OpenAILLM("m", url, "key", api, max_retries=0, **kw)


def test_responses_returns_the_reasoning_summary(server):
    replies, got, url = server
    replies.append((200, responses(GOOD, ["まず役職を考える。", "A を疑う。"])))
    r = make(url, "responses").ask("sys", ["きのう", "きょう"], "選んで", FIELDS, effort="low")
    assert r.data == {"inner": "A が怪しい", "target": "A"} and not r.error
    assert (r.reasoning, r.reasoning_kind) == ("まず役職を考える。\n\nA を疑う。", "summary")
    assert r.usage == dict(input=60, cached=40, written=0, output=30, reasoning=20, calls=1)
    path, body = got[0]
    assert body["input"][1]["content"] == "きのう\nきょう\n\n選んで"
    assert path == "/v1/responses" and body["reasoning"] == {"effort": "low", "summary": "auto"} and body["store"] is False
    assert body["text"]["format"]["strict"] and list(body["text"]["format"]["schema"]["properties"]) == ["inner", "target"]


def test_raw_reasoning_wins_over_summary(server):
    replies, _, url = server
    replies.append((200, responses(GOOD, ["要約"], ["生の思考"])))
    r = make(url, "responses").ask(*ASK)
    assert (r.reasoning, r.reasoning_kind) == ("生の思考", "raw")


def test_summary_refused_is_noted_and_the_call_still_works(server, capsys):
    replies, got, url = server
    refused = {"error": {"message": "Your organization must be verified to generate reasoning summaries.",
                         "type": "invalid_request_error", "param": "reasoning.summary", "code": "unsupported_value"}}
    replies += [(400, refused), (200, responses(GOOD)), (200, responses(GOOD))]
    m = make(url, "responses")
    r = m.ask(*ASK)
    assert r.data and r.reasoning == "" and r.reasoning_kind == ""
    assert len(m.notes) == 1 and "要約を取れない" in m.notes[0] and "要約を取れない" in capsys.readouterr().err
    m.ask(*ASK)
    assert "reasoning" not in got[2][1]       # 次からは頼まない


@pytest.mark.parametrize("reply", [chat(GOOD, reasoning_content="じっくり考えた"), chat(GOOD, reasoning="じっくり考えた"),
                                   chat("<think>じっくり考えた</think>\n" + GOOD)])
def test_chat_reads_the_raw_reasoning(server, reply):
    replies, got, url = server
    replies.append((200, reply))
    r = make(url, "auto").ask(*ASK)      # base_url があれば chat
    assert got[0][0] == "/v1/chat/completions"
    assert r.data["target"] == "A" and (r.reasoning, r.reasoning_kind) == ("じっくり考えた", "raw") and "think" not in r.raw


def test_bad_form_is_asked_again_once(server):
    replies, got, url = server
    replies += [(200, chat('{"inner": "x", "target": "Z"}')), (200, chat(GOOD))]
    r = make(url, "chat").ask(*ASK)
    assert r.data["target"] == "A" and r.usage["calls"] == 2 and r.usage["input"] == 200
    assert "候補にない：Z" in got[1][1]["messages"][1]["content"]
    replies += [(200, chat("だめ")), (200, chat("だめ"))]
    r = make(url, "chat").ask(*ASK)
    assert r.data is None and r.error


def test_fatal_and_passing_errors(server):
    replies, _, url = server
    err = lambda m, c=None: {"error": {"message": m, "type": "x", "code": c}}  # noqa: E731
    replies.append((401, err("bad key")))
    with pytest.raises(llm.FatalLLMError):
        make(url, "responses").ask(*ASK)
    replies.append((429, err("You exceeded your current quota", "insufficient_quota")))
    with pytest.raises(llm.FatalLLMError):
        make(url, "responses").ask(*ASK)
    replies.append((503, err("busy")))
    r = make(url, "responses").ask(*ASK)
    assert r.data is None and "busy" in r.error


def test_clean():
    f = {"n": F("int", "", hi=10), "p": F("scores", "", ("A", "B")), "l": F("list", ""), "m": F("memo", "")}
    assert llm.clean(f, {"n": 12, "p": {"A": "70", "B": -5}, "l": ["x", " "], "m": None}) == (
        {"n": 10, "p": {"A": 70, "B": 0}, "l": ["x"], "m": ""}, "")
    assert llm.clean(f, {"n": 1, "p": {"A": 1}})[1] == "p に B の値がない"
    assert llm.clean(f, {"n": float("nan")})[0] is None and llm.clean(f, [])[0] is None
    assert llm.clean({"t": F("text", "")}, {"t": " "})[1] == "t が空"
    use = {"input": 1_000_000, "output": 2_000_000, "cached": 10_000_000, "written": 1_000_000}
    assert llm.cost("claude-fable-5-2", use) == pytest.approx(8 + 80 + 2 + 10) and llm.cost("?", {}) is None
