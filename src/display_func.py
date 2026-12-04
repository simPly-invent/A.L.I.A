"""Console output of the agent: summary on stdout, events on stderr."""

from __future__ import annotations

import re
import shutil
import sys
import textwrap
from datetime import datetime
from typing import Any, Callable

Listener = Callable[[str, dict[str, Any]], None]
_listener: Listener | None = None


def set_listener(listener: Listener | None) -> None:
    """Send the events below to `listener` (the TUI) instead of printing."""
    global _listener
    _listener = listener


def emit(kind: str, **data: Any) -> bool:
    """Hand an event to the listener; False when there is none."""
    if _listener is None:
        return False
    _listener(kind, data)
    return True


def err(msg: str) -> None:
    print(msg, file=sys.stderr)


def show_llm_debug(
        step: int, model: str, api_url: str, prompt: str, text: str) -> None:
    err(f"[step {step}] {model} ({api_url})")
    err(f"  prompt systeme : {prompt}")
    err(f"  reponse        : {text[:200]}")


def show_pause(seconds: float) -> None:
    if emit("notice", text=f"tous les modeles indisponibles -> pause "
            f"{seconds:.0f} s puis nouveau tour"):
        return
    err(f"tous les modeles indisponibles -> pause {seconds:.0f} s "
        "puis nouveau tour")


def show_switch(status: int | str, model: str, api_url: str) -> None:
    """Silent: the TUI only refreshes its status bar, /bench has the rest."""
    emit("switch", status=status, model=model, api_url=api_url)


def show_error(msg: str) -> None:
    if emit("error", text=msg):
        return
    err(msg)


DIM = "\033[2m"
BOLD = "\033[1m"
GREEN = "\033[32m"
RED = "\033[31m"
CYAN = "\033[36m"
RESET = "\033[0m"
MAX_SHOWN_LINES = 8
ANSWER_COLUMNS = 80
LINE_PREFIX = re.compile(r"\s*(?:>\s?|(?:[-*+]|\d+[.)])\s+)?")


def clip_lines(text: str, max_lines: int = MAX_SHOWN_LINES) -> str:
    lines = text.strip().splitlines()
    if len(lines) > max_lines:
        lines = lines[:max_lines] + [f"... (+{len(lines) - max_lines} lines)"]
    return "\n".join(lines)


def show_step(step: int, code: str, observation: str) -> None:
    """Print the code a chat step ran and the start of its observation."""
    if emit("step", step=step, code=code, observation=observation):
        return
    print(f"{DIM}--- step {step} ---")
    if code:
        print("\n".join(f"  > {line}" for line in code.splitlines()))
    print("\n".join(f"  {line}" for line in
                    clip_lines(observation).splitlines()) + RESET)


def wrap_line(line: str, width: int) -> list[str]:
    """Wrap one markdown line, list items and quotes keep their indent."""
    prefix = LINE_PREFIX.match(line).group()  # type: ignore[union-attr]
    follow = prefix if prefix.strip().startswith(">") else " " * len(prefix)
    return textwrap.wrap(
        line[len(prefix):], width, initial_indent=prefix,
        subsequent_indent=follow, break_long_words=False,
        break_on_hyphens=False,
    ) or [line]


def wrap_answer(text: str, width: int = ANSWER_COLUMNS) -> str:
    """Wrap prose at `width` columns; code blocks and tables stay as is."""
    lines: list[str] = []
    in_code = False
    for line in text.splitlines():
        if line.lstrip().startswith(("```", "~~~")):
            in_code = not in_code
        if (in_code or len(line) <= width or line.lstrip().startswith(
                ("```", "~~~", "|")) or not line.strip()):
            lines.append(line)
        else:
            lines.extend(wrap_line(line, width))
    return "\n".join(lines)


def show_check(check: int, total: int) -> None:
    """Announce that the model is asked to verify its work."""
    if emit("check", check=check, total=total):
        return
    print(f"{DIM}--- verification {check}/{total}: le resultat "
          f"correspond-il a la demande ? ---{RESET}")


def show_verify(round_: int, total: int, problems: list[str]) -> None:
    """Announce that friday sends the answer back, and why."""
    lines = [f"- {problem.splitlines()[0]}" for problem in problems]
    text = (f"Controle {round_}/{total} : la reponse ne correspond pas aux "
            "faits, retour a l'agent\n" + "\n".join(lines))
    if emit("verify", text=text):
        return
    print(f"{DIM}--- {text} ---{RESET}")


def show_rewrite(text: str) -> None:
    """Show how the message was rewritten before it was sent."""
    if emit("rewrite", text=f"compris : {text}"):
        return
    print(f"{DIM}compris : {text}{RESET}")


def show_answer(answer: str) -> None:
    width = min(ANSWER_COLUMNS, shutil.get_terminal_size().columns)
    print(f"\n{GREEN}{BOLD}friday{RESET}\n{wrap_answer(answer, width)}\n")


def show_diff(diff: str) -> None:
    """Print a unified diff, colored like ``git diff``."""
    for line in diff.splitlines():
        if line.startswith(("+++", "---")):
            print(f"{BOLD}{line}{RESET}")
        elif line.startswith("+"):
            print(f"{GREEN}{line}{RESET}")
        elif line.startswith("-"):
            print(f"{RED}{line}{RESET}")
        elif line.startswith("@@"):
            print(f"{CYAN}{line}{RESET}")
        else:
            print(line)


# (until this hour, greeting, farewell): the first one that is not past.
DAY_PARTS = (
    (5, "Bonsoir, monsieur. Encore debout ?", "Bonne nuit, monsieur."),
    (12, "Bonjour, monsieur.", "Bonne journée, monsieur."),
    (18, "Bon après-midi, monsieur.", "Bonne fin de journée, monsieur."),
    (22, "Bonsoir, monsieur.", "Bonne soirée, monsieur."),
    (24, "Bonsoir, monsieur. Il se fait tard.", "Bonne nuit, monsieur."),
)


def day_part(now: datetime | None = None) -> tuple[str, str]:
    """The greeting and the farewell for the time of day."""
    hour = (now or datetime.now().astimezone()).hour
    for until, greeting, farewell in DAY_PARTS:
        if hour < until:
            return greeting, farewell
    return DAY_PARTS[-1][1:]


def greeting(now: datetime | None = None) -> str:
    return day_part(now)[0]


def farewell(now: datetime | None = None) -> str:
    return day_part(now)[1]


def show_turn_stats(used_in: int, used_out: int, model: str,
                    history_tokens: int) -> None:
    print(f"{DIM}[{model} | session {used_in} in / {used_out} out | "
          f"history ~{history_tokens} tokens]{RESET}")
