"""MCP server exposing the files of a local project to the chat agent.

Every tool is rooted at one directory (``--root``, default: the current
directory) and refuses any path that resolves outside of it, symlinks
included. The tools run in this server's process, never in the sandbox:
the sandboxed code only reaches the project through them.
"""

from __future__ import annotations

import argparse
import ast
import atexit
import difflib
import fnmatch
import json
import logging
import os
import platform
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import zipfile
from functools import lru_cache
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import httpx
from mcp.server import MCPServer

try:
    import tomllib  # type: ignore[import-not-found,unused-ignore]
except ModuleNotFoundError:  # Python 3.10: TOML is checked only with tomli
    try:
        import tomli as tomllib
    except ModuleNotFoundError:
        tomllib = None

logging.getLogger("httpx").setLevel(logging.WARNING)

SKIPPED_DIRS = frozenset({
    ".git", ".venv", "venv", "node_modules", "__pycache__", ".mypy_cache",
    ".pytest_cache", ".ruff_cache", ".tox", "dist", "build",
    "backup_memory",
})
MAX_LISTED_FILES = 300
MAX_SEARCH_MATCHES = 100
MAX_FILE_BYTES = 2_000_000
UNREADABLE = "(binary or too large file)"
# Archives read_file opens: a package handed with the subject.
ARCHIVE_SUFFIXES = frozenset({".whl", ".zip"})
ARCHIVE_TEXT_SUFFIXES = frozenset({
    ".py", ".pyi", ".md", ".txt", ".rst", ".toml", ".cfg", ".json",
    ".c", ".h", ".js", ".ts"})
ARCHIVE_TEXT_NAMES = frozenset({"METADATA", "README", "LICENSE"})
MAX_SEARCH_RESULTS = 8
MAX_HISTORY_LISTED = 20
# read_image: the vision models tried in turn (one without a key, over its
# quota or answering nothing is skipped), the image formats, and the size
# an image is reduced to (longest side, in pixels) to save tokens.
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".tif",
                  ".tiff"}
MAX_IMAGE_SIDE = 2048
MAX_IMAGE_BYTES = 20_000_000
VISION_TIMEOUT_SECONDS = 60.0
LOCAL_VISION_TIMEOUT_SECONDS = 300.0
VISION_PROMPT = (
    "You describe an image to a coding assistant that cannot see it. First "
    "copy every visible text exactly, in reading order: code, errors, logs, "
    "commands, interface labels, numbers (code in fenced blocks). Then "
    "describe briefly what the text does not say: layout, diagram, chart, "
    "interface, picture.")
HISTORY_ID_RE = re.compile(r"[\w.-]+")
WEB_TIMEOUT_SECONDS = 15.0
SEARCH_URL = "https://html.duckduckgo.com/html/"
USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) friday"
RESULT_RE = re.compile(
    r'<a[^>]*class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>'
    r'(?:.*?class="result__snippet"[^>]*>(.*?)</a>)?',
    re.S,
)
# Package manager -> install command, in detection order.
INSTALL_COMMANDS = {
    "brew": "brew install {}",
    "apt-get": "sudo apt-get install -y {}",
    "dnf": "sudo dnf install -y {}",
    "yum": "sudo yum install -y {}",
    "pacman": "sudo pacman -S --noconfirm {}",
    "zypper": "sudo zypper install -y {}",
    "apk": "sudo apk add {}",
    "winget": "winget install {}",
    "choco": "choco install {}",
    "scoop": "scoop install {}",
}
# Program -> package name per manager, when it differs from the program.
PROGRAM_PACKAGES = {
    "pdftotext": {
        "brew": "poppler", "apt-get": "poppler-utils",
        "dnf": "poppler-utils", "yum": "poppler-utils",
        "pacman": "poppler", "zypper": "poppler-tools",
        "apk": "poppler-utils", "winget": "oschwartz10612.Poppler",
        "choco": "poppler", "scoop": "poppler",
    },
    "rg": {"apt-get": "ripgrep", "dnf": "ripgrep", "yum": "ripgrep",
           "pacman": "ripgrep", "zypper": "ripgrep", "apk": "ripgrep",
           "brew": "ripgrep", "winget": "BurntSushi.ripgrep.MSVC",
           "choco": "ripgrep", "scoop": "ripgrep"},
    "rustc": {"apt-get": "rustc", "dnf": "rust", "yum": "rust",
              "pacman": "rust", "zypper": "rust", "apk": "rust",
              "brew": "rust", "winget": "Rustlang.Rustup",
              "choco": "rustup.install", "scoop": "rustup"},
    "go": {"apt-get": "golang-go", "dnf": "golang", "yum": "golang",
           "zypper": "go", "winget": "GoLang.Go", "choco": "golang"},
    "javac": {"apt-get": "default-jdk", "dnf": "java-latest-openjdk-devel",
              "yum": "java-latest-openjdk-devel", "pacman": "jdk-openjdk",
              "zypper": "java-devel", "apk": "openjdk17", "brew": "openjdk",
              "winget": "Microsoft.OpenJDK.21", "choco": "openjdk",
              "scoop": "openjdk"},
    "node": {"apt-get": "nodejs", "dnf": "nodejs", "yum": "nodejs",
             "pacman": "nodejs", "zypper": "nodejs", "apk": "nodejs",
             "winget": "OpenJS.NodeJS", "choco": "nodejs", "scoop": "nodejs"},
}
# Language -> (source suffixes, main file, compile argv or None, run argv),
# run by run_code in a fresh temporary directory. In the compile argv,
# "{sources}" expands to every file with one of the suffixes and "{flags}"
# to the caller's extra flags; the first word may list fallback compilers.
LANGUAGES: dict[str, tuple[tuple[str, ...], str, list[str] | None,
                           list[str]]] = {
    "c": ((".c",), "main.c",
          ["gcc|clang|cc", "-std=c17", "-Wall", "-Wextra", "-g", "{flags}",
           "-o", "main", "{sources}", "-lm"], ["./main"]),
    "cpp": ((".cpp", ".cc", ".cxx"), "main.cpp",
            ["g++|clang++", "-std=c++20", "-Wall", "-Wextra", "-g",
             "{flags}", "-o", "main", "{sources}"], ["./main"]),
    "rust": ((".rs",), "main.rs",
             ["rustc", "--edition", "2021", "-g", "{flags}", "-o", "main",
              "main.rs"], ["./main"]),
    "go": ((".go",), "main.go",
           ["go", "build", "{flags}", "-o", "main", "{sources}"], ["./main"]),
    "java": ((".java",), "Main.java",
             ["javac", "{flags}", "{sources}"], ["java", "Main"]),
    "javascript": ((".js",), "main.js", None, ["node", "main.js"]),
    "python": ((".py",), "main.py", None, [sys.executable, "main.py"]),
    "bash": ((".sh",), "main.sh", None, ["bash", "main.sh"]),
}
LANGUAGE_ALIASES = {
    "c++": "cpp", "cxx": "cpp", "rs": "rust", "golang": "go",
    "js": "javascript", "node": "javascript", "py": "python",
    "sh": "bash", "shell": "bash",
}
# One sandbox per language: its own directory, kept for the session (the
# files of a call stay for the next ones, until reset=True), its own HOME
# and temporary directory, and its own limits: (memory in MB, default
# seconds of run, MB a file may reach). Runtimes that reserve a lot of
# virtual memory up front (JVM, V8, Go) get no memory cap: they would not
# even start under one.
LANGUAGE_LIMITS: dict[str, tuple[int | None, int, int]] = {
    "c": (1024, 10, 64),
    "cpp": (1024, 10, 64),
    "rust": (1024, 10, 64),
    "go": (None, 10, 64),
    "java": (None, 15, 64),
    "javascript": (None, 10, 64),
    "python": (2048, 10, 64),
    "bash": (512, 10, 16),
}
# A sandbox's own files (HOME caches, temporary files): never compiled.
SPACE_DIRS = (".home", ".tmp")
# Suffix -> checker commands, the first installed one wins. They print
# nothing on a clean file. "{file}" is the file relative to the root,
# "{includes}" the -I flags of a C/C++ project, "{tmp}" a scratch directory.
# A first word may list fallbacks, as in LANGUAGES.
C_CHECK = ["gcc|clang|cc", "-fsyntax-only", "-Wall", "-Wextra", "{includes}",
           "{file}"]
CPP_CHECK = ["g++|clang++", "-fsyntax-only", "-std=c++20", "-Wall", "-Wextra",
             "{includes}", "{file}"]
CHECKERS: dict[str, list[list[str]]] = {
    ".py": [["ruff", "check", "-q", "--no-cache", "--output-format=concise",
             "{file}"],
            ["flake8", "--select=E9,F", "{file}"],
            ["pyflakes", "{file}"]],
    ".c": [C_CHECK], ".h": [C_CHECK],
    ".cpp": [CPP_CHECK], ".cc": [CPP_CHECK], ".cxx": [CPP_CHECK],
    ".hpp": [CPP_CHECK], ".hh": [CPP_CHECK],
    ".rs": [["rustc", "--edition", "2021", "--crate-type", "lib",
             "-A", "dead_code", "--error-format", "short",
             "--emit", "metadata", "--out-dir", "{tmp}", "{file}"]],
    ".go": [["go", "vet", "{file}"]],
    ".java": [["javac", "-proc:none", "-d", "{tmp}", "{file}"]],
    ".js": [["node", "--check", "{file}"]],
    ".mjs": [["node", "--check", "{file}"]],
    ".cjs": [["node", "--check", "{file}"]],
    ".sh": [["shellcheck", "-f", "gcc", "{file}"], ["bash", "-n", "{file}"]],
    ".bash": [["shellcheck", "-f", "gcc", "{file}"], ["bash", "-n", "{file}"]],
}
# Directories searched for headers, besides the file's own and the root.
INCLUDE_DIRS = ("include", "includes", "inc")
CHECKED_SUFFIXES = frozenset(CHECKERS) | {".json", ".toml"}
# A checker's own stack trace (node --check), useless to the model.
STACK_FRAME_RE = re.compile(r"\s+at .*(?:\binternal/|\bnode:)")
DIAGNOSTIC_TIMEOUT = 60
DIAGNOSTIC_LINES = 25
MAX_CHECKED_FILES = 50
# An edit adding at least this many lines that the file already holds is
# flagged: the sign of an edit run again and again.
DUPLICATE_MIN_LINES = 3
# One pip requirement: name, optional [extras], optional version specs.
# No option (`--index-url`), path or URL can get through.
REQUIREMENT_RE = re.compile(
    r"[A-Za-z0-9][A-Za-z0-9._-]*(\[[A-Za-z0-9,._-]+\])?"
    r"([<>=!~]=?[A-Za-z0-9.*+!_-]+(,[<>=!~]=?[A-Za-z0-9.*+!_-]+)*)?")
COMMAND_NOT_FOUND_RE = re.compile(
    r"(?:^|: )([\w.+-]+): (?:command )?not found", re.M)
SKIPPED_TAGS = frozenset({"script", "style", "noscript", "svg", "head"})
BLOCK_TAGS = frozenset({
    "p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6",
    "pre", "section", "article", "table",
})


@lru_cache(maxsize=1)
def package_manager() -> tuple[str, str | None]:
    """(OS description, package manager found on this machine or None)."""
    system = platform.system()
    if system == "Darwin":
        name = f"macOS {platform.mac_ver()[0]} ({platform.machine()})"
        return name, "brew" if shutil.which("brew") else None
    if system == "Linux":
        try:
            release = platform.freedesktop_os_release()
            name = release.get("PRETTY_NAME", "Linux")
        except OSError:
            name = "Linux"
    else:
        name = f"{system} {platform.release()}"
    name += f" ({platform.machine()})"
    for manager in INSTALL_COMMANDS:
        if manager != "brew" and shutil.which(manager):
            return name, manager
    return name, "brew" if shutil.which("brew") else None


def space_env(space: Path) -> dict[str, str]:
    """The environment of a program run in `space`: its own HOME and
    temporary directory. Toolchain managers that keep their toolchains in
    the real HOME (rustup) still find them."""
    home = Path.home()
    return {**os.environ,
            "RUSTUP_HOME": os.environ.get("RUSTUP_HOME",
                                          str(home / ".rustup")),
            "CARGO_HOME": os.environ.get("CARGO_HOME", str(home / ".cargo")),
            "HOME": str(space / ".home"), "TMPDIR": str(space / ".tmp")}


def install_hint(program: str) -> str:
    """Error for a missing `program`, with the install command of this OS.

    The command is only suggested: the model must ask the user before
    running it.
    """
    system, manager = package_manager()
    message = f"Error: {program} is not installed on this machine ({system})."
    packages = PROGRAM_PACKAGES.get(program, {})
    if manager is None:
        if system.startswith("macOS"):
            return (f"{message} Homebrew is missing too: suggest to the user "
                    "to install it from https://brew.sh, then "
                    f"`brew install {packages.get('brew', program)}`.")
        return (f"{message} No known package manager was found: ask the "
                "user how to install it.")
    package = packages.get(manager, program)
    command = INSTALL_COMMANDS[manager].format(package)
    return (f"{message} Install command for this machine: `{command}`. "
            "Ask the user before running it.")


class TextExtractor(HTMLParser):
    """Visible text of an HTML page, one block per line."""

    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self.skipping = 0

    def handle_starttag(self, tag: str, attrs: list) -> None:
        if tag in SKIPPED_TAGS:
            self.skipping += 1
        elif tag in BLOCK_TAGS:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in SKIPPED_TAGS and self.skipping:
            self.skipping -= 1
        elif tag in BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self.skipping:
            self.parts.append(data)

    def text(self) -> str:
        lines = (" ".join(line.split())
                 for line in "".join(self.parts).splitlines())
        return "\n".join(line for line in lines if line)


def html_to_text(html: str) -> str:
    """Strip tags, scripts and styles from `html`."""
    parser = TextExtractor()
    parser.feed(html)
    return parser.text()


def result_url(href: str) -> str:
    """Real target of a DuckDuckGo result link (``/l/?uddg=<url>``)."""
    target = parse_qs(urlparse(href).query).get("uddg")
    return target[0] if target else href


def image_url(path: Path) -> str:
    """The image as a data URL, reduced to MAX_IMAGE_SIDE, in PNG."""
    import base64
    import io

    from PIL import Image
    with Image.open(path) as opened:
        opened.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))
        image = (opened if opened.mode in ("RGB", "RGBA", "L")
                 else opened.convert("RGBA"))
        data = io.BytesIO()
        image.save(data, "PNG")
    return "data:image/png;base64," + base64.b64encode(
        data.getvalue()).decode()


def describe_image(image: str, prompt: str) -> str:
    """What the first vision model able to answer says of `image`: the
    "vision" role of models.json, in order."""
    from llm.registry import spec_for_model
    from schemas.models_config import ROLES
    failures = []
    for model in ROLES.get("vision", ()):
        try:
            spec = spec_for_model(model)
        except ValueError:
            continue
        key = os.environ.get(spec.api_key_env, "").split(",")[0].strip()
        if not key and spec.local:
            key = "local"
        if not key:
            continue
        try:
            response = httpx.post(
                spec.api_url, timeout=(LOCAL_VISION_TIMEOUT_SECONDS
                                       if spec.local
                                       else VISION_TIMEOUT_SECONDS),
                headers={"Authorization": f"Bearer {key}"},
                json={"model": model, "messages": [{
                    "role": "user", "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": image}},
                    ]}]})
            response.raise_for_status()
            text = response.json()["choices"][0]["message"].get("content")
        except (httpx.HTTPError, ValueError, KeyError, IndexError) as e:
            failures.append(f"{model}: {e}")
            continue
        if text and text.strip():
            return text.strip()
        failures.append(f"{model}: empty answer")
    return ("Error: no vision model could read the image"
            + (f" ({'; '.join(failures)})" if failures else
               " (no vision model with a key in the vision role of "
               "models.json)"))


class MCPServerWorkspace:
    def __init__(
        self,
        root: Path,
        allow_network: bool = True,
        allow_run_code: bool = True,
        timeout: int = 300,
        max_std_length: int = 10000,
    ):
        """Build the MCP server and register its tools.

        ``run_command`` runs any shell command: the chat asks the user
        before each step that calls it.

        Args:
            root: Directory the tools are confined to.
            allow_network: Also register ``web_search`` and ``fetch_url``.
            allow_run_code: Also register ``run_code``, which compiles and
                runs a C, C++, Rust, Go, Java, ... program.
            timeout: Wall-clock limit, in seconds, for one shell command.
            max_std_length: Maximum number of characters kept in a tool's
                result before truncation.
        """
        self.root = root.resolve()
        self.allow_network = allow_network
        self.allow_run_code = allow_run_code
        self.timeout_timer = timeout
        self.max_std_length = max_std_length
        self.originals: dict[Path, str | None] = {}
        # Files read_file showed this session: only those (and the files
        # written this session) may be overwritten whole.
        self.read_paths: set[Path] = set()
        # Files written since the last diagnostics() call, in write order.
        self.unchecked: dict[Path, None] = {}
        # Content before the current turn changed them, then one group per
        # past turn: path -> (content before, content after), for undo().
        self.turn_changes: dict[Path, str | None] = {}
        self.turns: list[dict[Path, tuple[str | None, str | None]]] = []
        # Root of the per-language sandboxes of run_code, made on first use.
        self.spaces: Path | None = None
        self.mcp = MCPServer("Workspace-tools")
        self.register_tools()
        self.register_resources()

    def _truncate(self, text: str) -> str:
        """Cut text to max_std_length chars, flagging it when trimmed."""
        if len(text) > self.max_std_length:
            return (
                text[: self.max_std_length]
                + f"... (truncated, {len(text)} chars total)"
            )
        return text

    def _resolve(self, filepath: str) -> Path:
        """Turn a user path into an absolute path inside the root.

        Raises:
            PermissionError: If the path escapes the root.
        """
        path = Path(filepath).expanduser()
        if not path.is_absolute():
            path = self.root / path
        path = path.resolve()
        if path != self.root and self.root not in path.parents:
            raise PermissionError(
                f"Error: {filepath} is outside the project root."
            )
        return path

    def _relative(self, path: Path) -> str:
        """Path relative to the root, as shown to the model."""
        return str(path.relative_to(self.root)) or "."

    def _walk(self, directory: Path) -> list[Path]:
        """Every file under `directory`, skipping caches and VCS dirs."""
        files: list[Path] = []
        for current, dirs, names in os.walk(directory):
            dirs[:] = sorted(d for d in dirs if d not in SKIPPED_DIRS)
            files.extend(Path(current) / name for name in sorted(names))
        return files

    @staticmethod
    def _matches(relative: str, pattern: str) -> bool:
        """True when a file matches a glob: `*.py` on its name, a pattern
        with a `/` (`src/*.py`, `**/*.py`) on its relative path."""
        while pattern.startswith("**/"):
            pattern = pattern[3:]
        if "/" not in pattern:
            return fnmatch.fnmatch(relative.rsplit("/", 1)[-1], pattern)
        return fnmatch.fnmatch(relative, pattern)

    @staticmethod
    def _python_syntax_error(filepath: str, content: str) -> str | None:
        """Return a syntax-error message if a .py `content` does not parse."""
        if not filepath.endswith(".py"):
            return None
        try:
            ast.parse(content)
        except SyntaxError as e:
            return f"{e.msg} (line {e.lineno})"
        return None

    def _read_text(self, path: Path) -> str:
        """Read a text file, refusing directories, huge and binary files."""
        if not path.is_file():
            raise FileNotFoundError(
                f"Error: File {self._relative(path)} not found."
            )
        if path.stat().st_size > MAX_FILE_BYTES:
            raise ValueError(
                f"Error: {self._relative(path)} is too large to read."
            )
        data = path.read_bytes()
        if b"\0" in data[:8192]:
            raise ValueError(
                f"Error: {self._relative(path)} is a binary file."
            )
        return data.decode("utf-8", errors="replace")

    def _current_text(self, path: Path) -> str | None:
        """Content of `path` for a diff: None when it does not exist."""
        if not path.is_file():
            return None
        try:
            return self._read_text(path)
        except (OSError, ValueError):
            return UNREADABLE

    def _remember(self, path: Path) -> None:
        """Keep the content `path` had before its first change, in the
        session and in the current turn."""
        if path not in self.originals:
            self.originals[path] = self._current_text(path)
        if path not in self.turn_changes:
            self.turn_changes[path] = self._current_text(path)

    def _checkpoint(self) -> None:
        """Close the current turn's group of changes."""
        if self.turn_changes:
            self.turns.append({
                path: (before, self._current_text(path))
                for path, before in self.turn_changes.items()
            })
            self.turn_changes = {}

    def _undo(self) -> str:
        """Put back the files of the last group, unless changed since."""
        self._checkpoint()
        if not self.turns:
            return "Nothing to undo."
        restored: list[str] = []
        skipped: list[str] = []
        for path, (before, after) in self.turns.pop().items():
            relative = self._relative(path)
            if UNREADABLE in (before, after):
                skipped.append(f"{relative} (binary or too large)")
                continue
            if self._current_text(path) != after:
                skipped.append(f"{relative} (changed since)")
                continue
            try:
                if before is None:
                    path.unlink(missing_ok=True)
                    restored.append(f"{relative} (deleted)")
                else:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(before)
                    restored.append(relative)
            except OSError as e:
                skipped.append(f"{relative} ({e})")
        lines = []
        if restored:
            lines.append(f"Restored: {', '.join(restored)}")
        if skipped:
            lines.append(f"Not restored: {', '.join(skipped)}")
        if self.turns:
            lines.append(f"{len(self.turns)} earlier turn(s) can be undone.")
        return "\n".join(lines) or "Nothing to undo."

    def _session_diff(self, filepath: str | None) -> str:
        """Unified diff of the changes made through these tools."""
        paths = sorted(self.originals)
        if filepath is not None:
            target = self._resolve(filepath)
            paths = [path for path in paths
                     if path == target or target in path.parents]
        chunks: list[str] = []
        for path in paths:
            before = self.originals[path]
            after = self._current_text(path)
            if before == after:
                continue
            relative = self._relative(path)
            if UNREADABLE in (before, after):
                chunks.append(f"Binary file {relative} changed")
                continue
            chunks.append("\n".join(difflib.unified_diff(
                (before or "").splitlines(), (after or "").splitlines(),
                f"a/{relative}" if before is not None else "/dev/null",
                f"b/{relative}" if after is not None else "/dev/null",
                lineterm="",
            )))
        return "\n".join(chunks)

    def _read_pdf(self, path: Path) -> str:
        """Text of a PDF, extracted with ``pdftotext``."""
        if not path.is_file():
            raise FileNotFoundError(
                f"Error: File {self._relative(path)} not found."
            )
        try:
            proc = subprocess.run(
                ["pdftotext", str(path), "-"],
                capture_output=True, timeout=self.timeout_timer, check=False,
            )
        except FileNotFoundError:
            raise ValueError(install_hint("pdftotext")) from None
        except subprocess.TimeoutExpired:
            raise ValueError(
                f"Error: {self._relative(path)}: pdftotext timed out."
            ) from None
        if proc.returncode != 0:
            raise ValueError(
                f"Error: {self._relative(path)}: "
                f"{proc.stderr.decode(errors='replace').strip()}"
            )
        return proc.stdout.decode("utf-8", errors="replace")

    def _read_archive(self, path: Path) -> str:
        """File list of a .whl or .zip, then the text of its sources and
        docs: the interface of a package handed with a subject."""
        if not path.is_file():
            raise FileNotFoundError(
                f"Error: File {self._relative(path)} not found."
            )
        with zipfile.ZipFile(path) as archive:
            members = [m for m in archive.infolist() if not m.is_dir()]
            parts = [f"Archive {self._relative(path)}, "
                     f"{len(members)} files:"]
            parts += [f"  {m.filename} ({m.file_size} bytes)"
                      for m in members]
            for member in members:
                name = member.filename.rsplit("/", 1)[-1]
                if (Path(name).suffix.lower() not in ARCHIVE_TEXT_SUFFIXES
                        and name not in ARCHIVE_TEXT_NAMES
                        or member.file_size > MAX_FILE_BYTES):
                    continue
                data = archive.read(member)
                if b"\0" in data[:8192]:
                    continue
                parts.append(f"\n===== {member.filename} =====")
                parts.append(data.decode("utf-8", errors="replace"))
        return "\n".join(parts)

    def _duplicate_warning(self, path: Path, text: str, old_str: str,
                           new_str: str) -> str:
        """Warning when an edit adds lines `text` already holds, whatever
        their indentation."""
        if old_str not in new_str:
            return ""
        added = [line.strip()
                 for line in new_str.replace(old_str, "", 1).splitlines()
                 if line.strip()]
        if len(added) < DUPLICATE_MIN_LINES:
            return ""
        present = "\n".join(line.strip() for line in text.splitlines()
                            if line.strip())
        if "\n".join(added) not in present:
            return ""
        return (f"\nWarning: the {len(added)} lines this edit adds were "
                f"already in {self._relative(path)}: if you are running the "
                "same edit again, stop and read the file instead.")

    def _write_text(self, path: Path, content: str) -> str:
        """Write `content`, then flag a Python syntax error if any."""
        self._remember(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
        self.unchecked[path] = None
        relative = self._relative(path)
        syntax_error = self._python_syntax_error(relative, content)
        if syntax_error:
            return (
                f"\nWarning: {relative} now has a syntax error: "
                f"{syntax_error}."
            )
        return ""

    def register_resources(self) -> None:
        """Register the ``workspace://root`` resource."""

        @self.mcp.resource("workspace://root", name="root")
        def get_root() -> str:
            """Absolute path of the project the tools are rooted at."""
            return str(self.root)

    def register_tools(self) -> None:
        """Register the workspace MCP tools.

        Registers:
            list_files: List project files matching a glob pattern.
            read_file: Read a file with line numbers (cat -n).
            write_file: Create or overwrite a file.
            edit_file: Replace an exact, unique string in a file.
            delete_file: Delete a file or a directory.
            session_diff: Diff of every change made through these tools.
            diagnostics: Compiler and linter errors of the changed files.
            search_code: Regex search across the project.
            get_diff: Unified git diff of the uncommitted changes.
            web_search: Search the web (unless --no-network).
            fetch_url: Read a web page as text (unless --no-network).
            run_code: Compile and run a program (unless --no-run-code).
            run_command: Run a shell command.
            checkpoint, undo: Turn groups behind the user's /undo.
        """

        @self.mcp.tool()
        def list_files(directory: str = ".", pattern: str = "*") -> str:
            """List project files matching a glob pattern, recursively.

            Args:
                directory: Directory to list, relative to the project root.
                pattern: A glob matched against file names (e.g. "*.py").

            Returns:
                One path per line, relative to the project root.
            """
            try:
                base = self._resolve(directory)
            except PermissionError as e:
                return str(e)
            if not base.is_dir():
                return f"Error: Directory {directory} not found."
            matches = [
                relative for relative in map(self._relative, self._walk(base))
                if self._matches(relative, pattern)
            ]
            if not matches:
                return "(no file found)"
            listed = "\n".join(matches[:MAX_LISTED_FILES])
            if len(matches) > MAX_LISTED_FILES:
                listed += (f"\n... +{len(matches) - MAX_LISTED_FILES} more, "
                           "narrow the directory or the pattern")
            return listed

        @self.mcp.tool()
        def read_file(
            filepath: str, start_line: int = 1, end_line: int | None = None
        ) -> str:
            """Read a file's content with line numbers, ``cat -n``-style.

            PDF files are converted to text first; a .whl or .zip archive
            gives its file list and the text of its sources and docs. A
            long file comes back truncated: read the rest with start_line.

            Args:
                filepath: Path to the file, relative to the project root.
                start_line: First line to include (1-based).
                end_line: Last line to include. When None, read to the end.

            Returns:
                Each requested line as ``<line_number>\tline_content``,
                or an error message.
            """
            try:
                path = self._resolve(filepath)
                suffix = path.suffix.lower()
                if suffix == ".pdf":
                    text = self._read_pdf(path)
                elif suffix in ARCHIVE_SUFFIXES:
                    text = self._read_archive(path)
                else:
                    text = self._read_text(path)
                lines = text.splitlines()
            except (OSError, ValueError, zipfile.BadZipFile) as e:
                return str(e)
            self.read_paths.add(path)
            start = max(start_line, 1)
            end = len(lines) if end_line is None else min(end_line,
                                                          len(lines))
            shown: list[str] = []
            size = 0
            for number in range(start, end + 1):
                line = f"{number:6}\t{lines[number - 1]}"
                if shown and size + len(line) > self.max_std_length:
                    # Cut on a line boundary and say where to continue.
                    shown.append(
                        f"... (truncated: lines {start}-{number - 1} of "
                        f"{len(lines)} shown. Read the rest with read_file("
                        f"{filepath!r}, start_line={number}))")
                    break
                shown.append(line)
                size += len(line) + 1
            return "\n".join(shown) or "(empty file)"

        @self.mcp.tool()
        def write_file(filepath: str, content: str) -> str:
            """Create a file, or overwrite it entirely, with `content`.

            Args:
                filepath: Path to the file, relative to the project root.
                    Missing parent directories are created.
                content: The full new content of the file.

            Returns:
                A success message, with a warning when a .py file no
                longer parses, or an error message.
            """
            try:
                path = self._resolve(filepath)
                if path.is_dir():
                    return f"Error: {filepath} is a directory."
                existed = path.exists()
                if (existed and path not in self.read_paths
                        and path not in self.originals):
                    # Never overwrite a file that was not read first.
                    return (f"Error: {filepath} already exists and you "
                            "have not read it: read_file it first, then "
                            "edit_file it (or write_file it whole).")
                warning = self._write_text(path, content)
            except OSError as e:
                return str(e)
            verb = "Overwrote" if existed else "Created"
            return (f"{verb} {self._relative(path)} "
                    f"({len(content.splitlines())} lines).{warning}")

        @self.mcp.tool()
        def edit_file(filepath: str, old_str: str, new_str: str) -> str:
            """Replace an exact, unique string in a file.

            Args:
                filepath: Path to the file, relative to the project root.
                old_str: The exact substring to replace. Must occur
                    exactly once in the file.
                new_str: The text to put in its place.

            Returns:
                A success message, or an explicit error message if the
                file is missing or old_str occurs zero or several times.
            """
            try:
                path = self._resolve(filepath)
                file = self._read_text(path)
            except (OSError, ValueError) as e:
                return str(e)
            occurence = file.count(old_str)
            if occurence == 0:
                return f"Error: String '{old_str}' not found in {filepath}."
            if occurence > 1:
                return (
                    f"Error: String '{old_str}' found {occurence} times in "
                    f"{filepath}. Please specify a unique string to replace."
                )
            try:
                warning = self._write_text(path,
                                           file.replace(old_str, new_str))
            except OSError as e:
                return str(e)
            warning += self._duplicate_warning(path, file, old_str, new_str)
            return f"Successfully edited {self._relative(path)}.{warning}"

        @self.mcp.tool()
        def delete_file(filepath: str, recursive: bool = False) -> str:
            """Delete a file, or a directory.

            Args:
                filepath: Path to delete, relative to the project root.
                recursive: Also delete a non-empty directory and
                    everything in it. An empty directory needs no flag.

            Returns:
                A success message, or an error message.
            """
            try:
                path = self._resolve(filepath)
            except PermissionError as e:
                return str(e)
            if path == self.root:
                return "Error: refusing to delete the project root."
            if not path.exists() and not path.is_symlink():
                return f"Error: {filepath} not found."
            relative = self._relative(path)
            try:
                if path.is_dir() and not path.is_symlink():
                    if recursive:
                        for file in self._walk(path):
                            self._remember(file)
                        shutil.rmtree(path)
                    elif any(path.iterdir()):
                        return (f"Error: {relative} is a non-empty "
                                "directory, pass recursive=True to delete "
                                "it with its content.")
                    else:
                        path.rmdir()
                else:
                    self._remember(path)
                    path.unlink()
            except OSError as e:
                return f"Error: {e}"
            return f"Deleted {relative}."

        @self.mcp.tool()
        def search_code(pattern: str, file_pattern: str = "*") -> str:
            """Search a regular expression across the project's files.

            Args:
                pattern: A Python regular expression.
                file_pattern: A glob matched against file names.

            Returns:
                One match per line as ``path:line_number line_content``.
            """
            try:
                regex = re.compile(pattern)
            except re.error as e:
                return f"Error: invalid regular expression: {e}"
            matches: list[str] = []
            for path in self._walk(self.root):
                if not self._matches(self._relative(path), file_pattern):
                    continue
                try:
                    text = self._read_text(path)
                except (OSError, ValueError):
                    continue
                for number, line in enumerate(text.splitlines(), 1):
                    if regex.search(line):
                        matches.append(f"{self._relative(path)}:{number} "
                                       f"{line.strip()[:200]}")
                if len(matches) >= MAX_SEARCH_MATCHES:
                    matches.append("... (too many matches, refine the "
                                   "pattern)")
                    break
            return self._truncate("\n".join(matches)) or "(no match)"

        @self.mcp.tool()
        def get_diff() -> str:
            """Return the unified git diff of the uncommitted changes."""
            return self._run(["git", "diff"]) or "(no change)"

        @self.mcp.tool()
        def session_diff(filepath: str | None = None) -> str:
            """Unified diff of what write_file, edit_file and delete_file
            changed since friday started, created and deleted files
            included, the user's own changes left out. Works outside git.

            Args:
                filepath: Only this file or directory, relative to the
                    project root. When None, every changed file.

            Returns:
                The diff, ``a/`` before and ``b/`` after, or "(no change)".
            """
            try:
                diff = self._session_diff(filepath)
            except PermissionError as e:
                return str(e)
            return self._truncate(diff) or "(no change)"

        @self.mcp.tool()
        def checkpoint() -> str:
            """Internal, called by friday at the end of each turn: close
            the group of changes the next undo() reverts. Do not call it.
            """
            self._checkpoint()
            return ""

        @self.mcp.tool()
        def undo() -> str:
            """Internal, behind the user's /undo: put back the files the
            last turn wrote, edited or deleted. Do not call it.

            Returns:
                The files restored, and those left alone because they
                changed since that turn.
            """
            return self._undo()

        @self.mcp.tool()
        def diagnostics(filepath: str | None = None) -> str:
            """Errors and warnings of the language's checker: ruff or
            flake8 (Python), gcc/g++ -fsyntax-only (C, C++), cargo check or
            rustc (Rust), go vet, javac, node --check, shellcheck or bash -n,
            and JSON/TOML parsing. friday runs it after every step that
            edits files and appends the result to the Observation.

            Args:
                filepath: A file or directory to check, relative to the
                    project root. When None, every file written by
                    write_file or edit_file since the last call.

            Returns:
                The problems found per file and the files found clean, or
                "" when there was nothing to check.
            """
            if filepath is None:
                paths = [path for path in self.unchecked if path.is_file()]
                self.unchecked.clear()
            else:
                try:
                    target = self._resolve(filepath)
                except PermissionError as e:
                    return str(e)
                if not target.exists():
                    return f"Error: {filepath} not found."
                paths = self._walk(target) if target.is_dir() else [target]
            paths = [path for path in paths
                     if path.suffix.lower() in CHECKED_SUFFIXES]
            return self._diagnostics(paths[:MAX_CHECKED_FILES])

        from schemas.models_config import ALL_LOCAL
        if self.allow_network:
            self.register_web_tools()
        # A local vision model reads images offline too.
        if self.allow_network or ALL_LOCAL:
            self.register_image_tool()

        if self.allow_run_code:
            self.register_run_code()

        self.register_history_tools()

        @self.mcp.tool()
        def run_command(command: str) -> str:
            """Run any shell command (make, git, a compiler, a package
            manager, ...) from the project root. The user approves each
            step that runs one. There is no terminal: a command must not
            wait for input (use -y, and sudo -n or ask the user).

            Args:
                command: The command, run with ``bash -c``.

            Returns:
                stdout, then stderr and the exit code when relevant.
            """
            return self._run(["bash", "-c", command]) or "(no output)"

    def _diagnostics(self, paths: list[Path]) -> str:
        """Report of every checker run on `paths`."""
        problems: list[str] = []
        clean: list[str] = []
        unchecked: list[str] = []
        # A crate or a package is checked as a whole: report it once.
        reported: dict[str, str] = {}
        for path in paths:
            relative = self._relative(path)
            report = self._check(path)
            if report is None:
                unchecked.append(relative)
            elif report in reported:
                problems.append(f"{relative}: same report as "
                                f"{reported[report]}")
            elif report:
                reported[report] = relative
                problems.append(f"{relative}:\n{report}")
            else:
                clean.append(relative)
        parts = problems
        if clean:
            parts.append(f"No problem: {', '.join(clean)}")
        if unchecked:
            parts.append(f"No checker installed for: {', '.join(unchecked)}")
        if not parts:
            return ""
        return self._truncate("Diagnostics:\n" + "\n".join(parts))

    def _check(self, path: Path) -> str | None:
        """Problems the checker of `path` reports: "" when clean, None when
        no checker is known or installed for it."""
        suffix = path.suffix.lower()
        if suffix == ".toml" and tomllib is None:
            return None
        if suffix in (".json", ".toml"):
            try:
                text = self._read_text(path)
                if suffix == ".json":
                    json.loads(text)
                else:
                    tomllib.loads(text)
            except (OSError, ValueError) as e:
                return f"  {e}"
            return ""
        for command in CHECKERS.get(suffix, []):
            with tempfile.TemporaryDirectory(prefix="friday-check-") as tmp:
                checker = self._checker_argv(command, path, Path(tmp))
                if checker is None:
                    continue
                argv, cwd = checker
                return self._run_checker(argv, cwd)
        return None

    def _checker_argv(self, command: list[str], path: Path,
                      tmp: Path) -> tuple[list[str], Path] | None:
        """Checker command for `path` and its directory, or None when the
        program is not installed.

        A Rust file of a Cargo crate is checked with ``cargo check`` and a
        Go file of a module with ``go vet`` on its package, since alone it
        would miss the rest of the crate or package.
        """
        project = self._project_dir(path)
        if command[0] == "rustc" and project.get("Cargo.toml"):
            command = ["cargo", "check", "-q", "--message-format=short"]
            cwd = project["Cargo.toml"]
        elif command[0] == "go" and project.get("go.mod"):
            command = ["go", "vet", "."]
            cwd = path.parent
        else:
            cwd = self.root
        program = self._program(command[0])
        if program is None:
            return None
        file = os.path.relpath(path, cwd)
        argv = [program]
        for word in command[1:]:
            if word == "{includes}":
                argv.extend(self._include_flags(path))
            else:
                argv.append(word.replace("{file}", file)
                            .replace("{tmp}", str(tmp)))
        return argv, cwd

    def _project_dir(self, path: Path) -> dict[str, Path]:
        """Nearest directory, up to the root, holding a Cargo.toml or a
        go.mod, per marker file."""
        found: dict[str, Path] = {}
        for directory in path.parents:
            for marker in ("Cargo.toml", "go.mod"):
                if marker not in found and (directory / marker).is_file():
                    found[marker] = directory
            if directory == self.root:
                break
        return found

    def _include_flags(self, path: Path) -> list[str]:
        """-I flags for the file's directory, the root and its usual header
        directories, so that a project's own headers are found."""
        directories = [path.parent, self.root]
        directories += [self.root / name for name in INCLUDE_DIRS
                        if (self.root / name).is_dir()]
        flags = []
        for directory in dict.fromkeys(directories):
            flags.append(f"-I{os.path.relpath(directory, self.root)}")
        return flags

    def _run_checker(self, argv: list[str], cwd: Path) -> str:
        """Run one checker, return its output cut to DIAGNOSTIC_LINES."""
        try:
            proc = subprocess.run(argv, cwd=cwd, capture_output=True,
                                  timeout=DIAGNOSTIC_TIMEOUT, check=False)
        except subprocess.TimeoutExpired:
            return f"  {argv[0]} timed out after {DIAGNOSTIC_TIMEOUT} s."
        except OSError as e:
            return f"  {argv[0]}: {e}"
        output = (proc.stdout + proc.stderr).decode(errors="replace")
        output = output.replace(f"{self.root}{os.sep}", "").strip()
        if not output:
            return (f"  {argv[0]} failed (exit code {proc.returncode})"
                    if proc.returncode != 0 else "")
        lines = [line for line in output.splitlines()
                 if not STACK_FRAME_RE.match(line)]
        if len(lines) > DIAGNOSTIC_LINES:
            lines = lines[:DIAGNOSTIC_LINES] + [
                f"... +{len(lines) - DIAGNOSTIC_LINES} lines"]
        return "\n".join(f"  {line}" for line in lines)

    def register_run_code(self) -> None:
        """Register ``run_code``, listing the toolchains found here."""
        installed = [
            language for language, (_, _, build, run) in LANGUAGES.items()
            if self._program((build or run)[0]) is not None
        ]
        missing = sorted(set(LANGUAGES) - set(installed))
        description = (
            f"Compile and run a program written in one of: "
            f"{', '.join(installed) or '(none)'}, in that language's own "
            "sandbox outside the project, and return the compiler's "
            "warnings and errors, the program's stdout, stderr and exit "
            "code (a crash such as a segfault is named). Each language has "
            "its own sandbox directory, kept for the session: the files of "
            "a call stay there for the next calls in that language (and are "
            "compiled with them) until reset=True. Use it to test C, C++, "
            "Rust, Go, Java, ... code; to build the project itself, run its "
            "own build command (make, cargo, ...) instead."
            + (f" Not installed: {', '.join(missing)}." if missing else "")
            + "\n\n"
            "Args:\n"
            "    language: c, cpp, rust, go, java, javascript, python or "
            "bash.\n"
            "    code: Source of the main file (main.c, main.rs, Main.java, "
            "...).\n"
            "    stdin: Text fed to the program's standard input.\n"
            "    args: Command-line arguments, shell-quoted.\n"
            "    flags: Extra compiler flags, e.g. \"-O2 "
            "-fsanitize=address\".\n"
            "    files: Other files next to the main one, {name: content} "
            "(headers, modules, input files); sources are compiled too.\n"
            "    timeout: Seconds the program may run (default: the "
            "language's own limit; the build has its own, longer one).\n"
            "    reset: Empty this language's sandbox first.\n"
        )

        @self.mcp.tool(description=description)
        def run_code(
            language: str,
            code: str,
            stdin: str = "",
            args: str = "",
            flags: str = "",
            files: dict[str, str] | None = None,
            timeout: int | None = None,
            reset: bool = False,
        ) -> str:
            name = language.strip().lower()
            name = LANGUAGE_ALIASES.get(name, name)
            if name not in LANGUAGES:
                return (f"Error: unknown language {language!r}, choose from: "
                        f"{', '.join(LANGUAGES)}.")
            try:
                extra_flags = shlex.split(flags)
                program_args = shlex.split(args)
            except ValueError as e:
                return f"Error: cannot parse flags or args: {e}"
            if timeout is None:
                timeout = LANGUAGE_LIMITS[name][1]
            timeout = max(1, min(timeout, self.timeout_timer))
            return self._run_code(name, code, files or {}, stdin,
                                  program_args, extra_flags, timeout, reset)

    @staticmethod
    def _program(candidates: str) -> str | None:
        """First installed program of ``"gcc|clang|cc"``, else None.

        friday's own environment is searched too, for the Python linters
        installed next to its interpreter.
        """
        own_bin = str(Path(sys.executable).parent)
        for program in candidates.split("|"):
            if program == sys.executable or shutil.which(program):
                return program
            if shutil.which(program, path=own_bin):
                return str(Path(own_bin) / program)
        return None

    def _space(self, language: str, reset: bool) -> Path:
        """The sandbox directory of `language`, created on first use, in
        a root removed when the server exits."""
        if self.spaces is None:
            self.spaces = Path(tempfile.mkdtemp(prefix="friday-sandbox-"))
            atexit.register(shutil.rmtree, self.spaces, ignore_errors=True)
        space = (self.spaces / language).resolve()
        if reset and space.exists():
            shutil.rmtree(space)
        for name in SPACE_DIRS:
            (space / name).mkdir(parents=True, exist_ok=True)
        return space

    def _run_code(self, language: str, code: str, files: dict[str, str],
                  stdin: str, args: list[str], flags: list[str],
                  timeout: int, reset: bool = False) -> str:
        """Write the sources to the language's sandbox, build, then run."""
        suffixes, main_file, build, run = LANGUAGES[language]
        memory, _, file_mb = LANGUAGE_LIMITS[language]
        workdir = self._space(language, reset)
        for filename, content in {**files, main_file: code}.items():
            path = (workdir / filename).resolve()
            if workdir not in path.parents:
                return f"Error: {filename} is outside the {language} sandbox."
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content)
        parts: list[str] = []
        kept = self._space_files(workdir)
        if len(kept) > 1:
            parts.append(f"---- {language} sandbox: {', '.join(kept)} ----")
        if build is not None:
            argv = self._build_argv(build, workdir, suffixes, flags)
            if argv is None:
                return install_hint(build[0].split("|")[0])
            output, built = self._run_limited(
                argv, workdir, "", self.timeout_timer, None, file_mb)
            if output:
                parts.append(f"---- build ({argv[0]}) ----\n{output}")
            if not built:
                parts.append("Build failed, the program did not run.")
                return "\n".join(parts)
        elif self._program(run[0]) is None:
            return install_hint(run[0])
        output, _ = self._run_limited(run + args, workdir, stdin,
                                      timeout, memory, file_mb)
        parts.append(f"---- run ----\n{output or '(no output)'}")
        return "\n".join(parts)

    @staticmethod
    def _space_files(workdir: Path) -> list[str]:
        """The files written in a sandbox, without its own directories
        and the built program."""
        return sorted(
            str(path.relative_to(workdir)) for path in workdir.rglob("*")
            if path.is_file() and path.name not in ("main", "Main.class")
            and path.relative_to(workdir).parts[0] not in SPACE_DIRS)

    def _build_argv(self, build: list[str], workdir: Path,
                    suffixes: tuple[str, ...],
                    flags: list[str]) -> list[str] | None:
        """Compile command with its placeholders expanded, or None."""
        compiler = self._program(build[0])
        if compiler is None:
            return None
        sources = sorted(
            str(path.relative_to(workdir)) for path in workdir.rglob("*")
            if path.suffix in suffixes
            and path.relative_to(workdir).parts[0] not in SPACE_DIRS
        )
        argv = [compiler]
        for word in build[1:]:
            if word == "{sources}":
                argv.extend(sources)
            elif word == "{flags}":
                argv.extend(flags)
            else:
                argv.append(word)
        return argv

    def _run_limited(self, argv: list[str], cwd: Path, stdin: str,
                     timeout: int, memory_mb: int | None,
                     file_mb: int = 64) -> tuple[str, bool]:
        """Run `argv` in the sandbox `cwd` under CPU, file-size and
        optional memory limits, with that sandbox as its HOME and
        temporary directory: its caches and scratch files stay there.

        The command gets its own process group, killed entirely on timeout,
        so a program that forks cannot outlive it.

        Returns:
            The folded output, and whether the command exited with 0.
        """
        limits = (f"ulimit -t {timeout + 1}; "
                  f"ulimit -f {file_mb * 2048}; ulimit -c 0; ")
        if memory_mb is not None:
            limits += f"ulimit -v {memory_mb * 1024} 2>/dev/null; "
        wrapped = ["sh", "-c", limits + 'exec "$@"', "sh", *argv]
        try:
            proc = subprocess.Popen(
                wrapped, cwd=cwd, stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                start_new_session=True,
                env=space_env(cwd),
            )
        except OSError as e:
            return f"Error: {e}", False
        try:
            stdout, stderr = proc.communicate(stdin.encode(), timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            stdout, stderr = proc.communicate()
            parts = [self._fold(stdout, stderr)] if stdout or stderr else []
            parts.append(f"Error: timed out after {timeout} s, killed.")
            return "\n".join(parts), False
        parts = [self._fold(stdout, stderr)] if stdout or stderr else []
        if proc.returncode < 0:
            name = signal.Signals(-proc.returncode).name
            parts.append(f"(killed by {name})")
        elif proc.returncode == 127:
            parts.append(install_hint(argv[0]))
        elif proc.returncode != 0:
            parts.append(f"(exit code {proc.returncode})")
        return "\n".join(parts), proc.returncode == 0

    def _fold(self, stdout: bytes, stderr: bytes) -> str:
        """stdout, then stderr under a header, both truncated."""
        parts: list[str] = []
        if stdout:
            parts.append(self._truncate(stdout.decode(errors="replace")))
        if stderr:
            parts.append("---- stderr ----\n"
                         + self._truncate(stderr.decode(errors="replace")))
        return "\n".join(parts)

    def register_web_tools(self) -> None:
        """Register ``web_search``, ``fetch_url`` and ``install_package``."""

        @self.mcp.tool()
        def install_package(packages: str) -> str:
            """Install Python packages the task needs, e.g. after an import
            fails with ModuleNotFoundError. The user is asked to approve
            first. They go into friday's own Python: import them from the
            next step on.

            Args:
                packages: pip requirements separated by spaces, e.g.
                    ``"pandas"`` or ``"requests==2.32.3 rich"``.

            Returns:
                The installer's output, or an error message.
            """
            specs = packages.split()
            bad = [spec for spec in specs
                   if not REQUIREMENT_RE.fullmatch(spec)]
            if not specs or bad:
                return (f"Error: not a package requirement: "
                        f"{' '.join(bad) or '(none)'}")
            uv = shutil.which("uv")
            argv = ([uv, "pip", "install", "--python", sys.executable]
                    if uv else [sys.executable, "-m", "pip", "install"])
            return self._run(argv + specs) or "(installed)"

        @self.mcp.tool()
        def web_search(query: str) -> str:
            """Search the web with DuckDuckGo.

            Args:
                query: The search terms.

            Returns:
                One result per block: title, URL, then a snippet.
            """
            try:
                response = httpx.post(
                    SEARCH_URL, data={"q": query},
                    headers={"User-Agent": USER_AGENT},
                    timeout=WEB_TIMEOUT_SECONDS, follow_redirects=True,
                )
                response.raise_for_status()
            except httpx.HTTPError as e:
                return f"Error: search failed: {e}"
            results = []
            for href, title, snippet in RESULT_RE.findall(response.text):
                results.append(f"{html_to_text(title)}\n{result_url(href)}\n"
                               f"{html_to_text(snippet or '')}")
                if len(results) >= MAX_SEARCH_RESULTS:
                    break
            return "\n\n".join(results) or "(no result)"

        @self.mcp.tool()
        def fetch_url(url: str) -> str:
            """Download a web page and return its visible text.

            Args:
                url: An http(s) URL.

            Returns:
                The page's text (HTML stripped), truncated, or an error
                message.
            """
            if urlparse(url).scheme not in ("http", "https"):
                return f"Error: not an http(s) URL: {url}"
            try:
                response = httpx.get(
                    url, headers={"User-Agent": USER_AGENT},
                    timeout=WEB_TIMEOUT_SECONDS, follow_redirects=True,
                )
                response.raise_for_status()
            except httpx.HTTPError as e:
                return f"Error: fetch failed: {e}"
            text = response.text
            if "html" in response.headers.get("content-type", ""):
                text = html_to_text(text)
            return self._truncate(text) or "(empty page)"

    def register_image_tool(self) -> None:
        """Register ``read_image``: a vision model reads the image and
        describes it, for the model of the session that only reads text."""

        @self.mcp.tool()
        def read_image(filepath: str, question: str = "") -> str:
            """Read an image of the project (a screenshot, a diagram, a
            photo of a subject): its text copied exactly, then what it
            shows.

            Args:
                filepath: The image's path, relative to the project root
                    (png, jpg, gif, webp, bmp, tiff).
                question: What to look for in it, if anything.

            Returns:
                The text and description of the image, or an error message.
            """
            try:
                target = self._resolve(filepath)
            except PermissionError as e:
                return str(e)
            if not target.is_file():
                return f"Error: {filepath} not found."
            if target.suffix.lower() not in IMAGE_SUFFIXES:
                return (f"Error: {filepath} is not an image "
                        f"({', '.join(sorted(IMAGE_SUFFIXES))}).")
            if target.stat().st_size > MAX_IMAGE_BYTES:
                return f"Error: {filepath} is too large."
            try:
                image = image_url(target)
            except OSError as e:
                return f"Error: cannot read {filepath} as an image: {e}"
            prompt = VISION_PROMPT + (
                f" Then answer: {question}" if question else "")
            return self._truncate(describe_image(image, prompt))

    def register_history_tools(self) -> None:
        """Register ``history`` and ``history_read``: the conversations
        friday saved (src/journal.py), read only."""
        from src.journal import HISTORY_DIR, conversations, load, summary

        @self.mcp.tool()
        def history(date: str = "", query: str = "") -> str:
            """List the past conversations with the user, newest first,
            to come back to one ("what did we say the day before
            yesterday?").

            Args:
                date: A day, ``"YYYY-MM-DD"``, worked out from today's date
                    for "yesterday" or "the day before yesterday"; empty
                    for any day.
                query: Words a question or an answer contains; empty for
                    all.

            Returns:
                One line per conversation: its id (for history_read), then
                its start, project, number of exchanges and first question.
            """
            found = [(path, data) for path, data in conversations(query)
                     if data.get("started", "").startswith(date)]
            return "\n".join(f"{path.stem}  {summary(data)}"
                             for path, data in found[:MAX_HISTORY_LISTED]
                             ) or "(no conversation)"

        @self.mcp.tool()
        def history_read(conversation_id: str) -> str:
            """Read a past conversation: every question and answer, in
            order, to go on from where it stopped.

            Args:
                conversation_id: An id listed by history().

            Returns:
                The exchanges, truncated when long, or an error message.
            """
            path = HISTORY_DIR / f"{conversation_id}.json"
            if (not HISTORY_ID_RE.fullmatch(conversation_id)
                    or not path.exists()):
                return f"Error: no conversation {conversation_id!r}."
            data = load(path)
            parts = [(f"Conversation started {data.get('started')} on "
                      f"{data.get('project')}")]
            for turn in data.get("turns", []):
                parts.append(f"[{turn['time']}] user: {turn['question']}\n"
                             f"friday: {turn['answer']}")
            return self._truncate("\n\n".join(parts))

    def _run(self, argv: list[str]) -> str:
        """Run a command in the root under the timeout, fold its output."""
        try:
            proc = subprocess.run(
                argv,
                cwd=self.root,
                capture_output=True,
                timeout=self.timeout_timer,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return f"Error: command timed out after {self.timeout_timer} s."
        except FileNotFoundError:
            return install_hint(argv[0])
        except OSError as e:
            return f"Error: {e}"
        parts: list[str] = []
        if proc.stdout:
            parts.append(self._truncate(proc.stdout.decode(errors="replace")))
        if proc.stderr:
            stderr = proc.stderr.decode(errors="replace")
            parts.append(f"---- stderr ----\n{self._truncate(stderr)}")
        if proc.returncode != 0:
            parts.append(f"(exit code {proc.returncode})")
        if proc.returncode == 127 and proc.stderr:
            missing = COMMAND_NOT_FOUND_RE.search(
                proc.stderr.decode(errors="replace"))
            if missing:
                parts.append(install_hint(missing.group(1)))
        return "\n".join(parts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog="server-workspace")
    parser.add_argument(
        "--root",
        default=".",
        help="Project directory the tools are confined to (default: .).",
    )
    parser.add_argument(
        "--no-network",
        default=False,
        action="store_true",
        help="Do not register web_search and fetch_url.",
    )
    parser.add_argument(
        "--no-run-code",
        default=False,
        action="store_true",
        help="Do not register run_code, which compiles and runs programs.",
    )
    parser.add_argument(
        "--http",
        default=False,
        action="store_true",
        help="Command to launch an MCP server with http.",
    )
    parser.add_argument(
        "--host",
        default="localhost",
        help="host to bind the server to (default: localhost)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8080,
        help="Config the port to bind the server to (default: 8080).",
    )
    args = parser.parse_args()

    root = Path(args.root)
    if not root.is_dir():
        print(f"Error: --root {args.root} is not a directory.",
              file=sys.stderr)
        sys.exit(1)
    server = MCPServerWorkspace(root, allow_network=not args.no_network,
                                allow_run_code=not args.no_run_code)

    if args.http:
        server.mcp.run("streamable-http", host=args.host, port=args.port)
    else:
        server.mcp.run()
