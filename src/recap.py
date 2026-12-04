"""The rolling recap: the turns dropped from the history, summarized.

The history keeps past turns as (question, answer, tools used) within
the profile's history_chars; past that the oldest turns leave it
(src/chat_session.py). Instead of being forgotten, they are folded into
a short recap, kept from turn to turn and given to the model in the
system prompt, so a long conversation keeps its thread (decisions, files,
names) at a fixed size.

The recap is written in a helper thread once a turn has ended, so the
answer is never delayed. The first available model of the "recap" role
of models.json writes it, else the turn's own model (no model swapped in
memory on a local server). FRIDAY_RECAP_MODEL names another model, or
none when empty: dropped turns are then forgotten, as before.
"""

from __future__ import annotations

import os

import httpx

from llm import make_llm
from schemas.models_config import ROLES

RECAP_MODEL_ENV = "FRIDAY_RECAP_MODEL"
TIMEOUT_SECONDS = 60.0
# A local model may have to be loaded into memory first.
LOCAL_TIMEOUT_SECONDS = 90.0
MAX_TOKENS = 1_200
# Upper bound of the recap kept, whatever the model writes.
RECAP_CHARS = 4_000
# Each dropped message as given to the model.
MESSAGE_CHARS = 3_000

PROMPT = f"""\
You keep the running summary of a conversation between a user and \
Friday, their coding assistant. Earlier turns no longer fit in Friday's \
memory: merge them into the summary so Friday keeps the thread.

Keep what later turns may need: the user's goals and preferences, \
decisions taken and why, files, functions, commands and names involved, \
what was done, what failed, what is left to do. Drop greetings, \
small talk and details already settled. Newer facts replace older ones.

Write in the conversation's language, as short factual bullet points, \
under {RECAP_CHARS // 5} words. Reply with the summary only: no title, \
no comment."""


def recap_model(available: list[str],
                current: str | None = None) -> str | None:
    """The model writing the recap: the first available one of the
    "recap" role, else `current` (the turn's model)."""
    if RECAP_MODEL_ENV in os.environ:
        model = os.environ[RECAP_MODEL_ENV]
        return model if model and model in available else None
    listed = [model for model in ROLES.get("recap", ())
              if model in available]
    if listed:
        return current if current in listed else listed[0]
    return current if current in available else None


def render(recap: str, dropped: list[dict]) -> str:
    """The model's input: the summary so far, then the turns to merge."""
    turns = "\n\n".join(
        f"{message['role']}: {message['content'][:MESSAGE_CHARS]}"
        for message in dropped)
    earlier = recap or "(empty)"
    return (f"Summary so far:\n{earlier}\n\n"
            f"Turns to merge into it:\n{turns}")


def summarize(model: str, recap: str,
              dropped: list[dict]) -> tuple[str | None, int, int]:
    """The recap with the `dropped` messages merged in, None when the
    model fails; also input and output tokens."""
    llm = make_llm(model)
    llm.timeout = TIMEOUT_SECONDS if llm.needs_key else LOCAL_TIMEOUT_SECONDS
    try:
        result = llm(PROMPT, [{"role": "user",
                               "content": render(recap, dropped)}],
                     max_tokens=MAX_TOKENS)
    except (httpx.HTTPError, RuntimeError):
        return None, 0, 0
    text = result.text.strip()
    if not text:
        return None, result.input_tokens, result.output_tokens
    if len(text) > RECAP_CHARS:
        text = text[:RECAP_CHARS].rsplit("\n", 1)[0]
    return text, result.input_tokens, result.output_tokens
