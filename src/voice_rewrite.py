"""An answer's code blocks and tables turned into speech by a small model.

speech.SpeechStream reads the prose of an answer as it is written, and
drops its code blocks: read aloud, "the fix is below" then silence tells
the listener nothing. When the answer reaches a code block or a table,
the reading pauses; at the end of the turn, the model of the "voice"
role of models.json rewrites the rest of the answer as French sentences
(what the code does, what the table shows), and that is read instead.
FRIDAY_VOICE_MODEL names another model, or none when empty: the rest is
then read as before, code dropped.
"""

from __future__ import annotations

import os
from collections.abc import Callable

import httpx

from llm import make_llm
from schemas.models_config import ROLES

VOICE_MODEL_ENV = "FRIDAY_VOICE_MODEL"
TIMEOUT_SECONDS = 8.0
# A local model may have to be loaded into memory first.
LOCAL_TIMEOUT_SECONDS = 20.0
MAX_TOKENS = 500
# What is sent: the end of what was already said, the rest in full up to
# this length.
SAID_CHARS = 600
REST_CHARS = 4_000

PROMPT = """\
You turn the end of a coding assistant's answer into what a French voice \
will say aloud. The listener cannot see the screen. The start of the \
answer was already said.

- Write plain spoken French: short sentences, no markdown, no list, no \
code, no URL, no emoji.
- A code block becomes one or two sentences saying what it does or what \
it changes, never read line by line. A command says what it is for.
- A table becomes a few sentences with what matters in it.
- Name files and functions simply: "le fichier speech", not a path.
- Add nothing the text does not say; do not repeat what was already said; \
no greeting, no closing question.
- At most four sentences, two for a single code block.

Reply with the spoken text only."""

Rewriter = Callable[[str, str], "str | None"]


def voice_model(available: list[str],
                current: str | None = None) -> str | None:
    """The model rewriting for the voice, when it has a key and quota:
    `current` (the turn's model) when the role lists it, since a local
    server holding one model at a time would otherwise swap models."""
    if VOICE_MODEL_ENV in os.environ:
        model = os.environ[VOICE_MODEL_ENV]
        return model if model and model in available else None
    listed = [model for model in ROLES.get("voice", ())
              if model in available]
    return current if current in listed else next(iter(listed), None)


def rewrite(model: str, said: str, rest: str) -> str | None:
    """`rest` of an answer as it is said aloud, after `said`; None when the
    model fails or answers nothing."""
    content = f"To say aloud:\n{rest[:REST_CHARS]}"
    if said.strip():
        content = (f"Already said:\n{said[-SAID_CHARS:]}\n\n{content}")
    llm = make_llm(model)
    llm.timeout = TIMEOUT_SECONDS if llm.needs_key else LOCAL_TIMEOUT_SECONDS
    if model.startswith("openai/gpt-oss"):
        llm.extra_payload["reasoning_effort"] = "low"
    try:
        result = llm(PROMPT, [{"role": "user", "content": content}],
                     max_tokens=MAX_TOKENS)
    except (httpx.HTTPError, RuntimeError):
        return None
    return result.text.strip() or None


def rewriter(available: Callable[[], list[str]],
             current: Callable[[], str] | None = None) -> Rewriter:
    """rewrite() with the voice model available when it is called;
    `current` gives the turn's model."""

    def call(said: str, rest: str) -> str | None:
        model = voice_model(available(), current() if current else None)
        if model is None:
            return None
        try:
            return rewrite(model, said, rest)
        except Exception:  # noqa: BLE001  (read as before)
            return None

    return call
