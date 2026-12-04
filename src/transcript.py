"""A spoken message corrected before the turn: Whisper's slips fixed.

Whisper transcribes /talk locally and mishears words ("le fichier spitch
point paille" for speech.py). When the intent model cannot rewrite the
message (src/intent.py: none set, as with the local models, whose
reading of intents was not reliable), the first available model of the
"transcript" role of models.json corrects the transcript alone, a far
simpler job than reading the intent; the turn's own model when the
role lists it (no model swapped in memory). FRIDAY_TRANSCRIPT_MODEL names
another model, or none when empty. A correction that strays too far
from what was heard (an answer instead of the message, a sentence
dropped) is not used.
"""

from __future__ import annotations

import difflib
import os
import re
import subprocess
from pathlib import Path

import httpx

from llm import make_llm
from schemas.models_config import ROLES

TRANSCRIPT_MODEL_ENV = "FRIDAY_TRANSCRIPT_MODEL"
TIMEOUT_SECONDS = 6.0
# A local model may have to be loaded into memory first.
LOCAL_TIMEOUT_SECONDS = 15.0
MAX_TOKENS = 400
CONTEXT_CHARS = 400
# Project words given to the model: file names, the branch.
MAX_WORDS = 80
# A correction differs from what was heard by a few words: under this
# similarity (difflib ratio, on lowercase letters), or past these length
# ratios, it is something else.
MIN_SIMILARITY = 0.6
LENGTH_RATIOS = (0.6, 1.5)
QUOTES = "\"'«»“”` "

PROMPT = """\
You correct the speech-to-text transcript of a message a French speaker \
said to Friday, their coding assistant. The transcriber mishears words: \
fix only those slips, the words cut or doubled, the punctuation and the \
obvious grammar. Technical words are often heard as French ones: restore \
them (file names like speech.py, "commit", "pull request", "Python", \
function names) when the previous exchange or the sense says so.

The project's file and branch names are listed after the transcript: \
use one only where the message names a file or a branch and the name \
sounds like what was heard ("spitch point paille" is speech.py). A word \
you cannot place stays as heard: never guess.

Keep the meaning, the person (first person stays first person) and every \
request; add nothing, answer nothing, translate nothing. When the \
transcript is already right, return it unchanged.

Reply with the corrected message only, plain text: no quotes, no \
markdown, no comment."""


def transcript_model(available: list[str],
                     current: str | None = None) -> str | None:
    """The model correcting transcripts, when it has a key and quota:
    `current` (the last turn's model) when the role lists it, since a
    local server holding one model at a time would otherwise swap models
    twice a turn, several seconds each."""
    if TRANSCRIPT_MODEL_ENV in os.environ:
        model = os.environ[TRANSCRIPT_MODEL_ENV]
        return model if model and model in available else None
    listed = [model for model in ROLES.get("transcript", ())
              if model in available]
    return current if current in listed else next(iter(listed), None)


def project_words(root: Path) -> tuple[str, ...]:
    """The words of the project at `root` a message may name: its git
    branch and its tracked file names, most shallow first; () outside
    git."""
    def git(*args: str) -> list[str]:
        try:
            return subprocess.run(
                ["git", "-C", str(root), *args], capture_output=True,
                text=True, timeout=2, check=True).stdout.split()
        except (OSError, subprocess.SubprocessError):
            return []

    files = sorted(git("ls-files"), key=lambda path: path.count("/"))
    names = dict.fromkeys(
        [*git("branch", "--show-current"),
         *(Path(path).name for path in files)])
    return tuple(names)[:MAX_WORDS]


def letters(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.lower()))


def plausible(heard: str, corrected: str) -> bool:
    """Whether `corrected` is `heard` with a few words fixed."""
    if not corrected:
        return False
    ratio = len(corrected) / max(len(heard), 1)
    if not LENGTH_RATIOS[0] <= ratio <= LENGTH_RATIOS[1]:
        return False
    return difflib.SequenceMatcher(
        None, letters(heard), letters(corrected)).ratio() >= MIN_SIMILARITY


def correct(model: str, heard: str, context: list[dict],
            words: tuple[str, ...] = ()) -> tuple[str | None, int, int]:
    """`heard` corrected, None when the model fails or strays; also input
    and output tokens. `context` is the previous exchange, `words` the
    project's (file names, branch)."""
    content = f"Transcript:\n{heard}"
    if words:
        content += ("\n\nFile and branch names of the project: "
                    + ", ".join(words[:MAX_WORDS]))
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
    text = result.text.strip()
    text = re.sub(r"^(?:transcript|message)\s*:\s*", "", text,
                  flags=re.IGNORECASE)
    text = re.sub(r"\*\*|__", "", text).strip(QUOTES)
    return ((text if plausible(heard, text) else None),
            result.input_tokens, result.output_tokens)
