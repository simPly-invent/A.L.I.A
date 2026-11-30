"""How long each turn takes to be answered, step by step.

begin() starts a turn's timing: at the end of the speech for a spoken
message (the listener knows when it fell silent), at the send for a
typed one. mark() notes, once per turn, when a step is reached: the
message sent, the model's first word, the end of the turn, the voice's
first sound; note() keeps a detail, such as the model. /latence shows
the last turns; each is also appended to LOG_FILE (one JSON line per
turn) once the next one begins.
"""
from __future__ import annotations

import json
import os
import threading
import time
from collections import deque
from pathlib import Path

LOG_FILE = Path(os.environ.get(
    "FRIDAY_LATENCY_LOG",
    Path.home() / ".local" / "share" / "friday" / "latency.jsonl"))
KEPT = 10
# The steps, in their usual order, with their label in /latence.
STEPS = (("transcript", "transcrit"), ("sent", "envoi"),
         ("intent", "intention"), ("verdict", "verdict"),
         ("first_word", "1er mot"),
         ("ack", "accuse"), ("first_sound", "1er son"),
         ("done", "fin du tour"))

_lock = threading.Lock()
_turns: deque[dict] = deque(maxlen=KEPT)


def begin(spoken: bool, at: float | None = None) -> None:
    """Start timing a turn from `at` (time.monotonic()), or now."""
    now = time.monotonic()
    with _lock:
        if _turns:
            save(_turns[-1])
        _turns.append({"spoken": spoken, "start": now if at is None else at,
                       "when": time.time(), "marks": {}})


def mark(step: str) -> None:
    """Note that `step` is reached in the current turn; the first time
    only."""
    now = time.monotonic()
    with _lock:
        if _turns:
            _turns[-1]["marks"].setdefault(step, now - _turns[-1]["start"])


def note(key: str, value: str) -> None:
    """Keep a detail of the current turn, such as the model asked."""
    with _lock:
        if _turns:
            _turns[-1][key] = value


def save(turn: dict) -> None:
    try:
        LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        with LOG_FILE.open("a", encoding="utf-8") as log:
            log.write(json.dumps({
                "when": round(turn["when"]), "spoken": turn["spoken"],
                "model": turn.get("model", ""),
                "intent": turn.get("intent", ""),
                **{step: round(seconds, 3)
                   for step, seconds in turn["marks"].items()}}) + "\n")
    except OSError:
        pass


def report() -> str:
    """The last turns, one line each: seconds from the end of the speech
    (or the send) to each step."""
    with _lock:
        turns = list(_turns)
    if not turns:
        return "aucun tour chronometre"
    lines = ["depuis la fin de ta phrase (oral) ou l'envoi (ecrit), en s"]
    lines.append("       " + "".join(f"{label:>12}" for _, label in STEPS))
    for turn in turns:
        marks = turn["marks"]
        cells = "".join(f"{marks[step]:12.2f}" if step in marks
                        else f"{'-':>12}" for step, _ in STEPS)
        lines.append(f"{'oral' if turn['spoken'] else 'ecrit':7}{cells}"
                     f"  {turn.get('model', '')} {turn.get('intent', '')}")
    return "\n".join(lines)
