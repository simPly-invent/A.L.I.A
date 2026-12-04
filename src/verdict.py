"""A local model judges each message first: is it objectively dumb?

Friday answers a dumb question or a bad idea bluntly (FRIDAY_PERSONA: a
joke, then "Non, plus sérieusement, vous êtes sérieux, là ?", then the
answer). Before the turn, the first available model of the "verdict"
role of models.json (a small local one, no quota spent) reads the
message with the last exchange and says, in JSON, whether it is dumb,
why, and which detail of it a joke could play on. Its verdict is pinned
to the message sent to the turn's model (Claude), which writes the
answer: a joke built on that detail, never one of the last jokes made,
kept in ~/.local/share/friday/jokes.json so they do not come back from
one session to the next. FRIDAY_VERDICT_MODEL names another model, or
none when empty: the turn's model then judges alone.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

import httpx

from llm import make_llm
from schemas.models_config import ROLES

VERDICT_MODEL_ENV = "FRIDAY_VERDICT_MODEL"
TIMEOUT_SECONDS = 5.0
# A local model may have to be loaded into memory first.
LOCAL_TIMEOUT_SECONDS = 12.0
MAX_TOKENS = 200
REQUEST_CHARS = 1_500
CONTEXT_CHARS = 400
# Shorter messages ("oui", "merci", "vas-y") are not judged.
MIN_CHARS = 12
JOKES_FILE = Path(os.environ.get(
    "FRIDAY_JOKES_FILE",
    Path.home() / ".local" / "share" / "friday" / "jokes.json"))
MAX_JOKES = 12
JOKE_CHARS = 200
JSON_OBJECT = re.compile(r"\{.*\}", re.DOTALL)
SERIOUS = re.compile(r"non,?\s+plus\s+s[ée]rieusement|no,?\s+seriously",
                     re.IGNORECASE)

PROMPT = """\
You judge the last message a user sent to their coding assistant, before \
the assistant answers it. Is it objectively dumb?

dumb is true only when, plainly:
- the question's answer is obvious, already in front of the user, or the \
question makes no sense;
- or the user's idea, plan or answer is objectively bad: wrong, naive, \
it skips the obvious, trades something precious for a trivial gain, or \
would plainly break something (data lost, a secret leaked, the project \
broken).
A normal question, even a beginner's, is not dumb. A greeting, a thanks, \
a short reply to the previous exchange, a plain request ("corrige ce \
bug", "explique ce fichier") is not dumb. When in doubt, false.

Reply with one JSON object and nothing else:
{"dumb": true|false, "why": "...", "angle": "..."}
- why: when dumb, what is wrong, in one short sentence; else "".
- angle: when dumb, the concrete detail of this very message a joke \
could play on (its words, its situation, what it would cause); else ""."""

NOTE_DUMB = """

[Pre-check by another model, not written by the user: this message \
looks objectively dumb. Why: {why} Angle for the joke: {angle}
If you agree, answer in the three beats. Make the joke new and specific \
to this message, from that angle or a better one you see: no generic \
comparison that would fit any question.{recent}
If, reading it, you clearly disagree, answer plainly.]"""

NOTE_RECENT = """ Jokes already made: never reuse their image, their \
pattern or their opening words: {jokes}."""

NOTE_FINE = """

[Pre-check by another model, not written by the user: this message is \
reasonable. Answer it plainly, without mocking it.]"""


@dataclass
class Verdict:
    dumb: bool
    why: str = ""
    angle: str = ""


def verdict_model(available: list[str]) -> str | None:
    """The model judging the messages, when it has a key and quota."""
    if VERDICT_MODEL_ENV in os.environ:
        model = os.environ[VERDICT_MODEL_ENV]
        return model if model and model in available else None
    return next((model for model in ROLES.get("verdict", ())
                 if model in available), None)


def parse_verdict(text: str) -> Verdict | None:
    """The JSON verdict in `text`, None when there is none."""
    match = JSON_OBJECT.search(text)
    if match is None:
        return None
    try:
        data = json.loads(match.group())
    except ValueError:
        return None
    if not isinstance(data, dict) or not isinstance(data.get("dumb"), bool):
        return None
    return Verdict(dumb=data["dumb"], why=str(data.get("why") or "").strip(),
                   angle=str(data.get("angle") or "").strip())


def judge(model: str, request: str,
          context: list[dict]) -> tuple[Verdict | None, int, int]:
    """The model's verdict on `request`, None when it fails or the
    message is too short to judge; also input and output tokens."""
    if len(request.strip()) < MIN_CHARS:
        return None, 0, 0
    content = request[:REQUEST_CHARS]
    if context:
        earlier = "\n".join(
            f"{message['role']}: {message['content'][:CONTEXT_CHARS]}"
            for message in context)
        content = (f"Previous exchange:\n{earlier}\n\n"
                   f"Message to judge:\n{content}")
    llm = make_llm(model)
    llm.timeout = TIMEOUT_SECONDS if llm.needs_key else LOCAL_TIMEOUT_SECONDS
    # No response_format: Ollama refuses it for some models (501); the
    # JSON object is found in the reply instead.
    try:
        result = llm(PROMPT, [{"role": "user", "content": content}],
                     max_tokens=MAX_TOKENS, temperature=0.0)
    except (httpx.HTTPError, RuntimeError):
        return None, 0, 0
    return (parse_verdict(result.text), result.input_tokens,
            result.output_tokens)


def recent_jokes() -> list[str]:
    """The last jokes made, oldest first."""
    try:
        jokes = json.loads(JOKES_FILE.read_text())
    except (OSError, ValueError):
        return []
    return [joke for joke in jokes if isinstance(joke, str)][-MAX_JOKES:]


def note(verdict: Verdict) -> str:
    """What is pinned to the message for the turn's model."""
    if not verdict.dumb:
        return NOTE_FINE
    jokes = recent_jokes()
    recent = (NOTE_RECENT.format(jokes=" | ".join(f"« {j} »" for j in jokes))
              if jokes else "")
    return NOTE_DUMB.format(why=verdict.why or "(not given)",
                            angle=verdict.angle or "(not given)",
                            recent=recent)


def joke_of(answer: str) -> str | None:
    """The joke opening `answer`: what comes before "Non, plus
    sérieusement"; None when the answer has no such turn."""
    match = SERIOUS.search(answer)
    if match is None:
        return None
    joke = " ".join(answer[:match.start()].split())
    return joke[:JOKE_CHARS] or None


def remember_joke(answer: str) -> None:
    """Keep the joke of `answer`, if any, for the next ones to differ."""
    joke = joke_of(answer)
    if joke is None:
        return
    jokes = [j for j in recent_jokes() if j != joke] + [joke]
    try:
        JOKES_FILE.parent.mkdir(parents=True, exist_ok=True)
        JOKES_FILE.write_text(json.dumps(jokes[-MAX_JOKES:],
                                         ensure_ascii=False, indent=1))
    except OSError:
        pass
