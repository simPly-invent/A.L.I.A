"""The turn's model chosen by how hard the request looks.

Before the turn's first request, the message gets a level, read at once
from its intent and a few patterns (no model call, so no wait):

- "simple": small talk, a general question ("c'est quoi un tuple ?").
  A quick model answers: the first available one of the "simple" role of
  models.json, else of the "fast" role, else the usual choice.
- "complex": a change that spans the project, a rewrite, an
  implementation from a subject, a long request in several steps. The
  first available model of the "complex" role answers, else the first
  of models.json (the largest first), even when slow.
- "normal": the rest, with the usual choice (the first model that
  answers in time, src/chat_session.py start_turn).

A turn that struggles (failing steps in a row, a step repeated, steps
without progress) moves once to a stronger model: the next one of the
"complex" role after the current one, else its first. A model chosen
with --model-name or /model is never changed, nor in /intense, which
already takes the strongest first. FRIDAY_ROUTING=off turns it all off.

The adaptive mode (/adaptive, --adaptive) gives each level to Claude
through the subscription: haiku the simple requests, sonnet the normal
ones, opus the complex ones, and a struggling turn climbs that ladder.
It applies in /intense too; a level whose Claude model is not available
(CLI missing, usage limit) keeps the choice above.
"""

from __future__ import annotations

import os
import re

from schemas.models_config import ROLES

from .intent import Intent

ROUTING_ENV = "FRIDAY_ROUTING"
LEVELS = ("simple", "normal", "complex")
# A request this long is rarely a one-line change.
LONG_REQUEST_CHARS = 500
# A short general question is simple.
SHORT_QUESTION_CHARS = 300
# Numbered or bulleted lines: a request in several steps.
STEP_LINE = re.compile(r"^\s*(?:\d+[.)]|[-*•])\s+\S", re.MULTILINE)
MIN_STEP_LINES = 3
# Failing steps in a row before the turn moves to a stronger model.
ESCALATE_FAILS = 2

COMPLEX_RE = re.compile(
    r"\b(?:refacto\w*|refactor\w*|r[ée]-?architectur\w*|architecture"
    r"|migr(?:e|er|ation|ate)\w*|r[ée][ée]cri(?:s|re|t|ture)\w*|rewrite"
    r"|impl[ée]ment\w*|from scratch|de z[ée]ro|from the ground"
    r"|tout le (?:projet|code)|toute la (?:base|codebase|code ?base)"
    r"|(?:whole|entire) (?:project|codebase|code ?base)"
    r"|plusieurs fichiers|multiple files|across files"
    r"|concurren\w*|race condition|deadlock|fuite m[ée]moire|memory leak"
    r"|optimi[sz]\w*|performance|s[ée]curit[ée]|security|audit"
    r"|projet du sujet|fais le projet|code[- ]le|nouvelle "
    r"fonctionnalit[ée]|new feature|conception|algorithm\w*)\b",
    re.IGNORECASE)


# The keyword patterns take any message they cannot place for small
# talk: one of these words, or a long message, is not left to a quick
# model on their word alone.
ACTION_RE = re.compile(
    r"\b(?:lance\w*|run|ex[ée]cute\w*|tests?|teste\w*|commit\w*|push\w*"
    r"|install\w*|build|compile\w*|d[ée]ploie\w*|deploy\w*|fichiers?|files?"
    r"|code|bug|erreurs?|errors?|fix\w*|corrige\w*|ajoute\w*|add|cr[ée]e\w*"
    r"|fais|make|modifie\w*|change\w*|supprime\w*|delete|regarde\w*)\b",
    re.IGNORECASE)
SMALL_TALK_CHARS = 80


# The adaptive mode's model for each level, weakest first.
ADAPTIVE_MODELS = {"simple": "claude-code:haiku",
                   "normal": "claude-code:sonnet",
                   "complex": "claude-code:opus"}


def routing_on() -> bool:
    """False when FRIDAY_ROUTING turns the routing off."""
    return os.environ.get(ROUTING_ENV, "").strip().lower() not in (
        "off", "0", "false", "no", "non")


def estimate(text: str, intent: Intent) -> str:
    """The level of the request `text`, read as `intent`."""
    hard_words = COMPLEX_RE.search(text) is not None
    steps = len(STEP_LINE.findall(text))
    if intent.kind == "chat" and not hard_words and (
            intent.source == "model"
            or (len(text) <= SMALL_TALK_CHARS
                and ACTION_RE.search(text) is None)):
        return "simple"
    if (intent.general and len(text) <= SHORT_QUESTION_CHARS
            and not hard_words):
        return "simple"
    if intent.kind in ("change", "run"):
        if (hard_words or len(text) > LONG_REQUEST_CHARS
                or steps >= MIN_STEP_LINES or intent.references
                or len(intent.renames) >= MIN_STEP_LINES):
            return "complex"
        return "normal"
    if intent.about_project and hard_words:
        # "audite l'architecture du projet": a long read.
        return "complex"
    return "normal"


def listed(role: str, available: list[str]) -> list[str]:
    """The available models of `role`, in its order."""
    return [model for model in ROLES.get(role, ()) if model in available]


def model_for(level: str, available: list[str],
              adaptive: bool = False) -> str | None:
    """The model for `level` among `available` (models.json's order),
    None to keep the usual choice; Claude's for the level when
    `adaptive`."""
    if adaptive and ADAPTIVE_MODELS[level] in available:
        return ADAPTIVE_MODELS[level]
    if level == "simple":
        return next(iter(listed("simple", available)
                         or listed("fast", available)), None)
    if level == "complex":
        return next(iter(listed("complex", available) or available), None)
    return None


def stronger(current: str, available: list[str],
             adaptive: bool = False) -> str | None:
    """A model stronger than `current`: the next one of the "complex"
    role after it, else the role's first (models.json's first without
    the role), or of haiku, sonnet, opus when `adaptive`; None when
    `current` is already the strongest."""
    ladder = ([model for model in ADAPTIVE_MODELS.values()
               if model in available] if adaptive else [])
    ladder = ladder or listed("complex", available) or available[:1]
    if current in ladder:
        after = ladder[ladder.index(current) + 1:]
        return after[0] if after else None
    return next((model for model in ladder if model != current), None)
