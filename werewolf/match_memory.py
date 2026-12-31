"""同じ実験の完了済み試合から、人物ごとの記憶を JSON に残す。"""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import knowledge

FILENAME = "match_memory.json"
RECENT_MATCH_COUNT = 3
FACTS = ("morning", "votes", "execution", "divine", "guard", "attack")
MEMORY_SPEECH = ("speech", "whisper")


def summarize(rows: list[dict], name: str) -> str:
    last = next(
        (row["seq"] for row in rows
         if (row["kind"] == "execution" and row["data"]["name"] == name)
         or (row["kind"] == "night_result" and row["data"]["victim"] == name)),
        None,
    )
    visible = knowledge.known(rows, name, upto=last)
    facts = [row for row in visible if row["kind"] in FACTS][-8:]
    speech = [row for row in visible if row["kind"] in MEMORY_SPEECH][-4:]
    lines = []
    for row in sorted(facts + speech, key=lambda row: row["seq"]):
        text = " ".join(knowledge.line(row, name).split())
        if row["kind"] in MEMORY_SPEECH and len(text) > 140:
            text = text[:140] + "…"
        lines.append(f"{row['day']}日目・{knowledge.PHASE_JA[row['phase']]}：{text}")
    return "\n".join(lines)


def sync(run_dir: Path, names: tuple[str, ...]) -> dict:
    """完了済みログから、まだ保存されていない試合だけを取り込む。"""
    path = run_dir / FILENAME
    matches = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    changed = False
    for result_path in run_dir.glob("g*/result.json"):
        game_dir = result_path.parent
        game_id = game_dir.name
        if game_id in matches or ".incomplete" in game_id:
            continue
        result = json.loads(result_path.read_text(encoding="utf-8"))
        if any(not error["harmless"] for error in result["errors"]):
            continue
        rows = knowledge.load(game_dir / "events.jsonl")
        matches[game_id] = {
            "ended": result["ended"],
            "players": {name: summarize(rows, name) for name in names},
        }
        changed = True
    if changed:
        temporary = NamedTemporaryFile(mode="w", encoding="utf-8", dir=run_dir, delete=False)
        temporary_path = Path(temporary.name)
        try:
            with temporary:
                json.dump(matches, temporary, ensure_ascii=False, indent=2)
                temporary.write("\n")
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)
    return matches


def recent(matches: dict, game_id: str, names: tuple[str, ...]) -> dict[str, list[str]]:
    previous = sorted(
        (key for key in matches if key != game_id),
        key=lambda key: (matches[key]["ended"], key),
    )
    return {
        name: [
            f"■ 試合 {key}\n{matches[key]['players'][name]}"
            for key in previous if matches[key]["players"].get(name)
        ][-RECENT_MATCH_COUNT:]
        for name in names
    }
