"""途中経過の表示（live.py）と、途中で止めたときのテスト"""
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
pytest.importorskip("poml")

import agents  # noqa: E402
import knowledge  # noqa: E402
import play  # noqa: E402
from llm import FakeLLM  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def texts():
    agents.warm()


def run(tmp_path, capsys, show, label=""):
    play.play_game(1000, FakeLLM(), tmp_path, show=show, label=label)
    return capsys.readouterr().out, knowledge.load(tmp_path / "events.jsonl")


def test_talk_shows_the_game_but_not_the_thoughts(tmp_path, capsys):
    out, rows = run(tmp_path, capsys, "talk")
    said = [r for r in rows if r["kind"] == "speech"]
    assert all(r["data"]["text"] in out for r in said) and out.count("を待っている → ") > 50
    assert "偽物の思考" not in out and "偽物のinner" not in out and "**" not in out
    assert out.index("── 1日目・会議・証言 ──") < out.index("証言（8 人）を待っている") < out.index(said[0]["data"]["text"])
    assert "処刑" in out and "投票 Ethan→" in out


def test_all_adds_thoughts_and_off_is_silent(tmp_path, capsys):
    out, rows = run(tmp_path / "a", capsys, "all", "g7")
    assert "偽物の思考" in out and "見立て（朝）" in out and all(x.startswith("g7 | ") for x in out.splitlines())
    assert run(tmp_path / "b", capsys, "off")[0] == ""


def test_closed_screen_does_not_stop_the_game(tmp_path, monkeypatch):
    class Closed:
        def write(self, x):
            raise BrokenPipeError
    monkeypatch.setattr(sys, "stdout", Closed())
    assert play.play_game(1000, FakeLLM(), tmp_path, show="talk")["winner"]


@pytest.mark.skipif(os.name == "nt", reason="Windows では Ctrl+C をテストから送れない")
def test_ctrl_c_stops_soon_and_leaves_something_to_read(tmp_path):
    code = f"""
import sys, time, pathlib
sys.path.insert(0, {str(HERE)!r})
import play, llm
from engine import Config
class Slow(llm.FakeLLM):
    def ask(self, *a, **k):
        time.sleep(0.3)
        return super().ask(*a, **k)
raise SystemExit(play.run_batch(pathlib.Path({str(tmp_path)!r}), [1, 2], Slow(), Config(), show="talk"))
"""
    p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, stderr=subprocess.PIPE, encoding="utf-8")
    for ln in p.stdout:
        if "挙手" in ln:
            break
    p.send_signal(signal.SIGINT)
    t0 = time.time()
    _, err = p.communicate(timeout=30)
    assert time.time() - t0 < 10 and p.returncode == 2 and "止めている" in err       # 2 試合とも終わっていない
    assert "発言" in (tmp_path / "g1" / "timeline.md").read_text(encoding="utf-8") and not (tmp_path / "g2").exists()
