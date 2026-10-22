"""History of the conversations, kept across sessions.

Each conversation is a JSON file in HISTORY_DIR, written again after every
exchange, so nothing is lost if jarvis stops abruptly. /history lists and
searches them, /resume brings one back into the session.
"""
from __future__ import annotations

import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any

HISTORY_DIR = Path(os.environ.get(
    "JARVIS_HISTORY_DIR",
    Path.home() / ".local" / "share" / "jarvis" / "history"))
UNSAFE = re.compile(r"[^\w.-]+")


class Journal:
    """The conversation being held, saved to its file at each exchange."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.new()

    def new(self) -> None:
        """Start another conversation (/new): another file."""
        self.path: Path | None = None
        self.data: dict[str, Any] = {
            "project": str(self.root),
            "started": now(),
            "turns": [],
        }

    def resume(self, path: Path) -> list[dict[str, Any]]:
        """Go on with the conversation saved in `path`; its turns."""
        self.path = path
        self.data = load(path)
        return self.data["turns"]

    def record(self, question: str, answer: str, tools: list[str],
               model: str) -> None:
        self.data["turns"].append({
            "time": now(),
            "model": model,
            "question": question,
            "answer": answer,
            "tools": list(dict.fromkeys(tools)),
        })
        if self.path is None:
            self.path = new_path(self.data["started"], self.root)
        save(self.path, self.data)


def new_path(started: str, root: Path) -> Path:
    """A file of its own for a conversation: date, project, and a number
    when another one started in the same second."""
    stem = (f"{datetime.fromisoformat(started):%Y-%m-%d_%H-%M-%S}_"
            f"{UNSAFE.sub('_', root.name) or 'projet'}")
    path = HISTORY_DIR / f"{stem}.json"
    number = 2
    while path.exists():
        path = HISTORY_DIR / f"{stem}_{number}.json"
        number += 1
    return path


def now() -> str:
    """Local time with its offset, to the second."""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def save(path: Path, data: dict[str, Any]) -> None:
    """Write `path` whole or not at all; only the user can read it."""
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    partial = path.with_suffix(".part")
    partial.write_text(json.dumps(data, ensure_ascii=False, indent=1),
                       encoding="utf-8")
    partial.chmod(0o600)
    partial.replace(path)


def load(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def conversations(query: str = "") -> list[tuple[Path, dict[str, Any]]]:
    """The saved conversations, newest first; with `query`, only those
    where a question or an answer contains it (case ignored)."""
    found = []
    for path in sorted(HISTORY_DIR.glob("*.json"), reverse=True):
        try:
            data = load(path)
        except (OSError, ValueError):
            continue
        text = " ".join(f"{turn['question']} {turn['answer']}"
                        for turn in data.get("turns", []))
        if query.lower() in text.lower():
            found.append((path, data))
    return found


def summary(data: dict[str, Any], width: int = 60) -> str:
    """One line: date, project, number of exchanges, first question."""
    turns = data.get("turns", [])
    first = " ".join(turns[0]["question"].split()) if turns else ""
    if len(first) > width:
        first = first[:width - 3] + "..."
    date = data.get("started", "")[:16].replace("T", " ")
    return (f"{date}  {Path(data.get('project', '')).name}  "
            f"({len(turns)} échange{'s' if len(turns) > 1 else ''})  {first}")
