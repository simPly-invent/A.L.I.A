"""The acknowledgment of a spoken message, written for that message.

When a /talk message is still unanswered after a moment, Friday says a
short phrase so the user knows it was heard (agent/agent_chat/tui.py).
The phrase is not picked from a list: a quick model writes it from the
message itself as soon as the turn starts, alongside the turn's first
request, and the voice synthesizes it right away (src/speech.py
prepare_ack). When it is not ready in time, nothing is said.

The model is the first available one of the "ack" role of models.json,
else of the "fast", "voice" or "transcript" roles; FRIDAY_ACK_MODEL
names another one, or none (no acknowledgment) when empty.
"""

from __future__ import annotations

import os
import re

import httpx

from llm import make_llm
from schemas.models_config import ROLES

ACK_MODEL_ENV = "FRIDAY_ACK_MODEL"
ROLE_ORDER = ("ack", "fast", "voice", "transcript")
TIMEOUT_SECONDS = 4.0
# A local model may have to be loaded into memory first.
LOCAL_TIMEOUT_SECONDS = 8.0
MAX_TOKENS = 200
REQUEST_CHARS = 600
CONTEXT_CHARS = 300
# Said while the work starts: a short spoken reply, a few words.
MAX_CHARS = 60
MAX_WORDS = 7
QUOTES = "\"'«»“”` "

PROMPT = """\
The user just said a message to Friday, their coding assistant, who \
answers by voice. Write what Friday replies at once, before working on \
it, the way a colleague answers out loud when asked something: a short, \
natural spoken reply that shows it heard this particular request and is \
getting to it, not a title or a label.

Rules: 2 to 5 words, in French (in another language only when the whole \
message is clearly written in it), dry and sarcastic, deadpan, to the \
user with "tu": a weary aside, a mock compliment or a pointed remark on \
this request, never rude, never a refusal. Name the subject, or what Friday is about to do with it, the way \
it would come out in a real conversation: an interjection, a short \
remark on the request, or straight to the point; avoid "ok" and "je \
regarde", which turn robotic once repeated. Do not answer the question, give no \
result, ask nothing back; nothing is done yet, so no past participle \
("lancés", "corrigé"). Friday is the one speaking: never say "Friday"; \
a greeting is answered with a greeting. Vary the wording from one \
message to the next: it must fit this message, not any request.

Reply with the phrase only: no quotes, no markdown, no comment."""


def ack_model(available: list[str]) -> str | None:
    """The model writing acknowledgments, when one has a key and quota."""
    if ACK_MODEL_ENV in os.environ:
        model = os.environ[ACK_MODEL_ENV]
        return model if model and model in available else None
    for role in ROLE_ORDER:
        for model in ROLES.get(role, ()):
            if model in available:
                return model
    return None


def clean(text: str) -> str | None:
    """The phrase as it may be said, None when it is not one."""
    text = re.sub(r"\*\*|__|`", "", text.strip()).strip(QUOTES)
    text = text.splitlines()[0].strip() if text else ""
    words = [word for word in text.split() if re.search(r"\w", word)]
    if not text or len(text) > MAX_CHARS or len(words) > MAX_WORDS:
        return None
    if text[-1] not in ".!?…":
        text += "."
    return text


def write_ack(model: str, request: str, context: list[dict],
              recent: list[str] | None = None,
              ) -> tuple[str | None, int, int]:
    """The acknowledgment of `request`, None when the model fails or
    strays; also input and output tokens. `context` is the previous
    exchange, for a short reply ("oui, vas-y"); `recent` the last
    acknowledgments said, not to be said again."""
    content = f"Message:\n{request[:REQUEST_CHARS]}"
    if recent:
        content += ("\n\nYour last replies were: " + " / ".join(recent)
                    + "\nThis one must start with another word and be "
                    "built differently.")
    if context:
        earlier = "\n".join(
            f"{message['role']}: {message['content'][:CONTEXT_CHARS]}"
            for message in context)
        content = f"Previous exchange:\n{earlier}\n\n{content}"
    llm = make_llm(model)
    llm.timeout = TIMEOUT_SECONDS if llm.needs_key else LOCAL_TIMEOUT_SECONDS
    if model.startswith("openai/gpt-oss"):
        llm.extra_payload["reasoning_effort"] = "low"
    try:
        result = llm(PROMPT, [{"role": "user", "content": content}],
                     max_tokens=MAX_TOKENS)
    except (httpx.HTTPError, RuntimeError):
        return None, 0, 0
    return clean(result.text), result.input_tokens, result.output_tokens
