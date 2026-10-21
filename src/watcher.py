"""Mentor mode: watch the project and comment on the developer's changes.

`RepoWatcher` polls the project's files (no git needed) and keeps the text
of each one, so a change comes back as a unified diff against what was
last reviewed. `review` sends that diff to the model with the mentor
prompt: one read-only completion, no tools, no sandbox, never a file
written.
"""

from __future__ import annotations

import difflib
import os
from pathlib import Path

from llm import LLMProvider
from schemas.tools.limits import (
    WATCH_DIFF_CHARS,
    WATCH_MAX_FILE_BYTES,
    WATCH_MAX_FILES,
    WATCH_MAX_TOKENS,
    WATCH_NOTE_CHARS,
)
from schemas.tools.prompts import (
    SYSTEM_PROMPT_WATCH,
    WATCH_TASK_AGENT,
    WATCH_TASK_AGENT_DONE,
    WATCH_TASK_DEVELOPER,
)

SKIPPED_DIRS = frozenset({
    ".git", ".venv", "venv", "node_modules", "__pycache__", ".mypy_cache",
    ".pytest_cache", ".ruff_cache", ".tox", "dist", "build", "target",
    ".idea", ".vscode",
})
# Secrets and generated files: never read, never sent to the model.
SKIPPED_FILES = frozenset({".env", ".DS_Store"})
SKIPPED_SUFFIXES = frozenset({
    ".pyc", ".o", ".so", ".a", ".dylib", ".class", ".lock", ".log",
    ".png", ".jpg", ".jpeg", ".gif", ".pdf", ".zip", ".gz",
})

Stamp = tuple[int, int]


def scan(root: Path) -> dict[Path, Stamp]:
    """(mtime, size) of every project file worth reading: no VCS, cache,
    secret, binary or huge file."""
    stamps: dict[Path, Stamp] = {}
    for current, dirs, names in os.walk(root):
        dirs[:] = [d for d in dirs if d not in SKIPPED_DIRS]
        for name in names:
            path = Path(current) / name
            if (name in SKIPPED_FILES or name.startswith(".env.")
                    or path.suffix.lower() in SKIPPED_SUFFIXES):
                continue
            try:
                stat = path.stat()
            except OSError:
                continue
            if stat.st_size <= WATCH_MAX_FILE_BYTES:
                stamps[path] = (stat.st_mtime_ns, stat.st_size)
            if len(stamps) >= WATCH_MAX_FILES:
                return stamps
    return stamps


class RepoWatcher:
    """Text of every project file, and what changed since the last diff."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.stamps: dict[Path, Stamp] = {}
        self.latest: dict[Path, Stamp] = {}
        self.texts: dict[Path, str] = {}
        self.rebaseline()

    def scan(self) -> dict[Path, Stamp]:
        """(mtime, size) of every watched file."""
        return scan(self.root)

    @staticmethod
    def read(path: Path) -> str | None:
        """Text of `path`, or None when it is gone or binary."""
        try:
            data = path.read_bytes()
        except OSError:
            return None
        if b"\0" in data[:8192]:
            return None
        return data.decode("utf-8", errors="replace")

    def rebaseline(self) -> None:
        """Take the current state as reviewed, without any diff.

        Called after an agent turn, so that the files the agent wrote are
        not commented on as if the developer had written them.
        """
        self.stamps = self.latest = self.scan()
        self.texts = {}
        for path in self.stamps:
            text = self.read(path)
            if text is not None:
                self.texts[path] = text

    def changed(self) -> set[Path]:
        """Files created, modified or deleted since the last diff."""
        stamps = self.latest = self.scan()
        paths = set(stamps) | set(self.stamps)
        return {path for path in paths
                if stamps.get(path) != self.stamps.get(path)}

    def stamp(self, path: Path) -> Stamp | None:
        """(mtime, size) of `path` at the last scan, None when gone."""
        return self.latest.get(path)

    def diff(self, paths: set[Path]) -> str:
        """Unified diff of `paths` against the last reviewed text, which
        becomes their current text."""
        chunks: list[str] = []
        for path in sorted(paths):
            relative = str(path.relative_to(self.root))
            before = self.texts.get(path)
            after = self.read(path) if path.exists() else None
            try:
                stat = path.stat()
                self.stamps[path] = (stat.st_mtime_ns, stat.st_size)
            except OSError:
                self.stamps.pop(path, None)
            if after is None:
                self.texts.pop(path, None)
            else:
                self.texts[path] = after
            if before == after:
                continue
            chunks.append("\n".join(difflib.unified_diff(
                (before or "").splitlines(), (after or "").splitlines(),
                f"a/{relative}" if before is not None else "/dev/null",
                f"b/{relative}" if after is not None else "/dev/null",
                lineterm="",
            )))
        text = "\n".join(chunks)
        if len(text) > WATCH_DIFF_CHARS:
            text = (text[:WATCH_DIFF_CHARS]
                    + f"\n... (diff truncated, {len(text)} chars total)")
        return text


def review(llm: LLMProvider, root: Path, diff: str, notes: list[str],
           files: list[str], by_agent: bool = False, final: bool = False,
           language: str = "French") -> tuple[str, int, int]:
    """The mentor's remarks on `diff`; also input and output tokens.

    `by_agent` says the changes come from jarvis's agent, which the
    mentor then explains instead of reviewing; `final` asks for the summary
    of the agent's whole turn, `files` being every file it changed. `notes`
    are the latest remarks, sent back so that they are not repeated.
    Raises what the provider raises (httpx errors).
    """
    if final:
        task, lines = WATCH_TASK_AGENT_DONE, 14
    elif by_agent:
        task, lines = WATCH_TASK_AGENT, 12
    else:
        task, lines = WATCH_TASK_DEVELOPER, 8
    system = (SYSTEM_PROMPT_WATCH.replace("{root}", str(root))
              .replace("{task}", task).replace("{lines}", str(lines))
              .replace("{language}", language))
    shown = diff or "(no change since your last remark)"
    content = (f"Changed files: {', '.join(files)}\n\n"
               f"Diff:\n```diff\n{shown}\n```")
    if notes:
        earlier = "\n".join(f"- {note[:WATCH_NOTE_CHARS]}" for note in notes)
        content = f"Your earlier remarks:\n{earlier}\n\n{content}"
    result = llm(system, [{"role": "user", "content": content}],
                 max_tokens=WATCH_MAX_TOKENS)
    return result.text.strip(), result.input_tokens, result.output_tokens
