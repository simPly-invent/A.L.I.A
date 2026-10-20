"""Shell commands the user always allows, so their steps skip approval.

A step skips the approval only when every command it runs is known: a
``run_command("...")`` call on a literal string. Any other way to start a
process (subprocess, os.system, a command built at run time) still asks.
"""

from __future__ import annotations

import ast
import os
import re
import shlex
from pathlib import Path

CONFIG_FILE = (Path(os.environ.get("XDG_CONFIG_HOME", "~/.config"))
               .expanduser() / "freecode" / "allowed_commands")
# Read-only commands and builds, until the user edits the list.
DEFAULT_COMMANDS = (
    "ls", "pwd", "cd", "cat", "head", "tail", "wc", "grep", "rg", "which",
    "echo", "diff", "file", "tree",
    "git status", "git diff", "git log", "git show", "git branch",
    "make", "gcc", "g++", "cc", "clang", "norminette", "valgrind",
    "cargo build", "cargo check", "cargo test", "cargo run",
    "go build", "go test", "go vet", "go run", "pytest", "npm test",
)
RUN_COMMAND = "run_command"
# Shell syntax that hides another command or writes a file: always asked.
UNSAFE_SHELL = re.compile(r"`|\$\(|<\(|>|<")
COMMAND_SEPARATOR = re.compile(r"\|\||&&|[;|&\n]")
# A word after the program that names a subcommand (`git status`).
SUBCOMMAND = re.compile(r"[a-z][a-z-]*")
ALWAYS_REPLIES = frozenset({"t", "toujours", "a", "always"})


def literal_commands(code: str) -> list[str] | None:
    """The commands `code` passes to run_command, or None when one of
    them is not a literal string (or the code does not parse)."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    commands: list[str] = []
    literal_names: set[int] = set()
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id == RUN_COMMAND):
            arguments = node.args + [keyword.value for keyword in
                                     node.keywords if keyword.arg == "command"]
            single = len(node.args) + len(node.keywords) == 1
            if (single and len(arguments) == 1
                    and isinstance(arguments[0], ast.Constant)
                    and isinstance(arguments[0].value, str)):
                commands.append(arguments[0].value)
                literal_names.add(id(node.func))
    for node in ast.walk(tree):
        if (isinstance(node, ast.Name) and node.id == RUN_COMMAND
                and id(node) not in literal_names):
            return None
    return commands


def command_prefix(command: str) -> str | None:
    """What "always allow" remembers of `command`: its program, plus its
    subcommand when it has one (``git status -s`` -> ``git status``)."""
    try:
        words = shlex.split(command)
    except ValueError:
        return None
    if not words:
        return None
    if len(words) > 1 and SUBCOMMAND.fullmatch(words[1]):
        return f"{words[0]} {words[1]}"
    return words[0]


class CommandAllowlist:
    """Command prefixes allowed without asking, kept in CONFIG_FILE."""

    def __init__(self, path: Path = CONFIG_FILE) -> None:
        self.path = path
        self.prefixes: list[str] = self.load()

    def load(self) -> list[str]:
        """The saved list, or the defaults when there is none yet."""
        try:
            lines = self.path.read_text().splitlines()
        except OSError:
            return list(DEFAULT_COMMANDS)
        return [line.strip() for line in lines
                if line.strip() and not line.lstrip().startswith("#")]

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("\n".join(self.prefixes) + "\n")

    def add(self, prefix: str) -> bool:
        """Allow `prefix`; False when it already was."""
        prefix = " ".join(prefix.split())
        if not prefix or prefix in self.prefixes:
            return False
        self.prefixes.append(prefix)
        self.save()
        return True

    def remove(self, prefix: str) -> bool:
        """Stop allowing `prefix`; False when it was not in the list."""
        prefix = " ".join(prefix.split())
        if prefix not in self.prefixes:
            return False
        self.prefixes.remove(prefix)
        self.save()
        return True

    def allows(self, command: str) -> bool:
        """True when every simple command of `command` starts with an
        allowed prefix, word for word."""
        if UNSAFE_SHELL.search(command):
            return False
        allowed = [prefix.split() for prefix in self.prefixes]
        parts = [part for part in COMMAND_SEPARATOR.split(command)
                 if part.strip()]
        if not parts:
            return False
        for part in parts:
            try:
                words = shlex.split(part)
            except ValueError:
                return False
            if not any(words[:len(prefix)] == prefix for prefix in allowed):
                return False
        return True
