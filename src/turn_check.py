"""End-of-turn check: the agent's answer against the facts of the turn.

The model's word is not enough: weak models answer "done, tests pass"
without having changed a file. Before an answer reaches the user, the
checks below compare it with what really happened in the project (the
files changed since the turn started, the tests run by alia itself).
Each problem found is sent back to the model as an observation, and the
ReAct loop goes on, as after a failed step.

Every check is deterministic and cheap; none calls the model.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable
from pathlib import Path

from .watcher import scan

# Verbs asking for a change to the project (French and English).
ACTION_RE = re.compile(
    r"\b(?:corrig\w*|r[ée]par\w*|renomm\w*|impl[ée]ment\w*|[ée]cri[st]\w*"
    r"|ajout\w*|cr[ée]{1,2}[rz]?|modifi\w*|supprim\w*|remplac\w*"
    r"|refactor\w*|mets? [àa] jour|mettre [àa] jour|fix\w*|rename\w*"
    r"|implement\w*|write|add|create|update|delete|remove|replace"
    r"|change)\b", re.I)
# "Comment la corriger ?": an action verb asked about, not asked for.
HOW_TO_RE = re.compile(
    r"\b(?:comment|how(?: to| do| can| should| would)?)\b[^.!?\n]{0,40}$",
    re.I)
# Verbs asking for a judgment of the project, not a change of it.
REVIEW_RE = re.compile(
    r"\b(?:check\w*|v[ée]rifi\w*|regard\w*|reli[st]\w*|relire|jug\w*"
    r"|avis|analys\w*|[ée]valu\w*|inspect\w*|review\w*|qu'en penses"
    r"|what do you think|look at)\b", re.I)
# A search, on the web or in the project: also a request to read only.
SEARCH_RE = re.compile(
    r"\b(?:cherch\w*|recherch\w*|trouv\w*|renseign\w*|internet|web"
    r"|google\w*|search\w*|look\s+up|find)\b", re.I)
# A question to explain or document something: read only too.
EXPLAIN_RE = re.compile(
    r"\b(?:expliqu\w*|c'est quoi|qu'est[- ]ce|comment (?:ça |ca )?"
    r"(?:fonctionne|marche)|pourquoi|d[ée]fini\w*|docs?|documentation"
    r"|explain\w*|what (?:is|are|does)|how (?:does|do|to|can)|why)\b"
    # A "how" question: "comment ajouter un test ?"
    r"|\bcomment\b[^.!?\n]*\?", re.I)
# Other verbs that ask for work on the project: with them, a request that
# also says "regarde" or "check" is not a judgment only.
WORK_RE = re.compile(
    r"\b(?:(?:fais|faites|faire)(?![- ](?:moi\s+)?(?:une|des)\s+recherch)"
    r"|cod(?:er|ez|e[- ](?:moi|la|le|les|un|une))"
    r"|g[ée]n[èée]r\w*|construi\w*|termin\w*"
    r"|compl[eè]t\w*|d[ée]velopp\w*|optimis\w*|nettoi\w*|nettoy\w*"
    r"|refai\w*|document(?:e|er|ez)|build|make|finish|generate"
    r"|optimi[sz]e|clean)\b", re.I)
FIX_RE = re.compile(r"\b(?:corrig\w*|r[ée]par\w*|fix\w*)\b", re.I)
TESTS_ASKED_RE = re.compile(
    r"\b(?:[ée]cri[st]\w*|ajout\w*|write|add)\b.{0,40}\btest", re.I)
KEEP_TESTS_RE = re.compile(
    r"(?:sans|ne)\s+(?:pas\s+)?(?:modifier|toucher|changer)\s+(?:aux|les)"
    r"\s+tests|without\s+(?:changing|modifying|touching)\s+the\s+tests",
    re.I)
RENAME_RE = re.compile(
    r"\b(?:renomm\w*|rename\w*)\s+[`'\"]?([A-Za-z_]\w*)[`'\"]?\s+"
    r"(?:en|to|as)\s+[`'\"]?([A-Za-z_]\w*)", re.I)
# A document the request implements: it must not change.
REFERENCE_RE = re.compile(
    r"\b(?:impl[ée]ment\w*|implement\w*|selon|d'apr[èe]s|suivant|following"
    r"|according to|lis|read)\s+(?:le |la |l'|the )?[`'\"]?"
    r"([\w./-]+\.(?:md|pdf|txt|rst))", re.I)
# The project's own things: a file or a path, "ce ..." or "mon ...",
# its tests and errors, a function named ("la fonction parse").
PROJECT_RE = re.compile(
    r"\b[\w-]+\.[a-z]{1,5}\b|\w/\w"
    r"|(?<![-'])\b(?:ce|cet|cette|ces|mon|ma|mes|notre|nos|this|my|our)"
    r"\s+(?!qu)\w"
    r"|\b(?:projet|fichiers?|dossiers?|repo\w*|d[ée]p[ôo]t|tests?|erreurs?"
    r"|bugs?|exceptions?|crash\w*|[ée]chou\w*|plant\w*|traceback|project"
    r"|files?|folders?|errors?|fail\w*)\b"
    r"|\b(?:le|la|les|the)\s+(?:fonction|function|module|classe|class"
    r"|variable|m[ée]thode|method)\s+\w", re.I)
DIFF_BLOCK_RE = re.compile(r"```diff\n(.*?)```", re.S)
CODE_BLOCK_RE = re.compile(r"```.*?```", re.S)
CODE_SUFFIXES = frozenset({
    ".py", ".c", ".h", ".cpp", ".hpp", ".rs", ".go", ".js", ".ts", ".java",
    ".sh", ".rb", ".php"})
FRENCH_WORDS = frozenset(
    "le la les des une est pour que dans pas avec sur du et qui je j'ai "
    "fichier tests ont été".split())
ENGLISH_WORDS = frozenset(
    "the and is to of with that for not are have has i i've file was "
    "were been now".split())
SEARCH_SUFFIXES = CODE_SUFFIXES | {".md", ".txt", ".toml", ".json", ".cfg"}
TEST_OUTPUT_LINES = 15
# Files empty by design.
EMPTY_ALLOWED = frozenset({"__init__.py", "py.typed", ".gitkeep"})
# Text files an agent creates as scratch copies (pdftotext > subject.txt).
TEXT_SUFFIXES = CODE_SUFFIXES | {".txt", ".md", ".json", ".toml", ".cfg",
                                 ".csv", ".yaml", ".yml", ".ini"}
# Shell tools whose job read_file does, and better.
READ_FILE_DOES = re.compile(r"\b(?:pdftotext|unzip|zipinfo)\b")
STEP_REPORT_FILES = 12


def asks_change(request: str) -> bool:
    """True when the request asks for a change of the project: an action
    verb that is not part of a "how to" question."""
    return any(HOW_TO_RE.search(request[:match.start()]) is None
               for match in ACTION_RE.finditer(request))


def asks_read_only(request: str) -> bool:
    """True when the request asks for a judgment ("vérifie ce fichier",
    "qu'en penses-tu ?"), a search ("cherche sur internet") or an
    explanation ("explique", "c'est quoi", "la doc de"), and for no
    change: the turn may only read, without the sandbox."""
    return (any(pattern.search(request) is not None
                for pattern in (REVIEW_RE, SEARCH_RE, EXPLAIN_RE))
            and WORK_RE.search(request) is None
            and not asks_change(request))


def asks_general_question(request: str) -> bool:
    """True when the request only asks to explain something general
    ("c'est quoi un tuple ?"): no judgment, no search, and no file,
    folder or "ce code" of the project named."""
    return (EXPLAIN_RE.search(request) is not None
            and REVIEW_RE.search(request) is None
            and SEARCH_RE.search(request) is None
            and PROJECT_RE.search(request) is None
            and asks_read_only(request))


def is_test_file(path: Path) -> bool:
    name = path.name
    return (name.startswith("test_") or name.endswith(("_test.py",
                                                       ".test.js",
                                                       ".spec.js",
                                                       ".test.ts",
                                                       ".spec.ts"))
            or "tests" in path.parts)


def language(text: str) -> str | None:
    """"fr" or "en" when the common words of `text` clearly say so."""
    words = re.findall(r"[a-zà-ÿ']+", CODE_BLOCK_RE.sub("", text).lower())
    french = sum(word in FRENCH_WORDS for word in words)
    english = sum(word in ENGLISH_WORDS for word in words)
    if french >= 2 and french > 2 * english:
        return "fr"
    if english >= 3 and english > 2 * french:
        return "en"
    return None


def fingerprints(root: Path) -> dict[Path, str]:
    """Hash of the content of every project file: a copy or a `touch`
    changes a file's mtime, not what it holds."""
    hashes = {}
    for path in scan(root):
        try:
            hashes[path] = hashlib.sha1(path.read_bytes()).hexdigest()
        except OSError:
            continue
    return hashes


def read(path: Path) -> str | None:
    try:
        return path.read_text(errors="replace")
    except OSError:
        return None


class TurnCheck:
    """What the project looked like when the turn started, and the checks
    of an answer against what it looks like now."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.before = fingerprints(root)
        # The project after the last step, for each step's report.
        self.last = dict(self.before)
        # True once alia ran the project's tests itself and they passed.
        self.tests_passed = False

    def changed(self) -> dict[Path, str]:
        """Files changed since the turn started: "created", "modified" or
        "deleted"."""
        now = fingerprints(self.root)
        changes = {}
        for path in set(now) | set(self.before):
            if path not in self.before:
                changes[path] = "created"
            elif path not in now:
                changes[path] = "deleted"
            elif now[path] != self.before[path]:
                changes[path] = "modified"
        return changes

    def step_report(self, code: str) -> str:
        """What the last step really did to the files: their names and
        sizes, the empty ones loud. Without it, a model that wrote a file
        through a shell redirect never learns the file came out empty."""
        now = fingerprints(self.root)
        lines = []
        for path in sorted(set(now) | set(self.last)):
            if path not in now:
                lines.append(f"{self.relative(path)}: deleted")
            elif now[path] != self.last.get(path):
                kind = "created" if path not in self.last else "modified"
                size = path.stat().st_size if path.exists() else 0
                empty = (not (read(path) or "").strip()
                         and path.name not in EMPTY_ALLOWED)
                lines.append(f"{self.relative(path)}: {kind}, {size} bytes"
                             + (" -- EMPTY, nothing was written in it"
                                if empty else ""))
        self.last = now
        if READ_FILE_DOES.search(code):
            lines.append("note: read_file reads a PDF or a .whl/.zip "
                         "directly; do not extract them to files.")
        if not lines:
            return ""
        if len(lines) > STEP_REPORT_FILES:
            lines = (lines[:STEP_REPORT_FILES]
                     + [f"... +{len(lines) - STEP_REPORT_FILES} more"])
        return "[files changed by this step]\n" + "\n".join(lines)

    def relative(self, path: Path) -> str:
        return str(path.relative_to(self.root))

    def problems(self, request: str, answer: str,
                 run_tests: Callable[[], str | None]) -> list[str]:
        """Every way `answer` does not match the facts, as messages for the
        model. `run_tests` runs the project's tests and returns their
        failing output, "" when they pass, None when they cannot run."""
        changes = self.changed()
        found: list[str] = []
        acting = asks_change(request)
        if acting and not changes:
            found.append(
                "The request asks for a change, but no file of the project "
                "changed during this turn: make the change with write_file "
                "/ edit_file. If no change is needed, answer again and say "
                "why.")
        found += self.empty_files(changes)
        found += self.protected_files(request, changes)
        found += self.leftover_names(request)
        found += self.invented_diff(answer, changes)
        if changes and any(path.suffix == ".py" and is_test_file(path)
                           for path in scan(self.root)):
            failure = run_tests()
            self.tests_passed = failure == ""
            if failure:
                found.append("alia ran the project's tests and they "
                             f"fail:\n{failure}")
        asked, answered = language(request), language(answer)
        if asked and answered and asked != answered:
            found.append(f"Your answer is not in the user's language "
                         f"({'French' if asked == 'fr' else 'English'}): "
                         "write it again in that language.")
        return found

    def empty_files(self, changes: dict[Path, str]) -> list[str]:
        empty = [self.relative(path) for path, kind in changes.items()
                 if kind != "deleted" and path.name not in EMPTY_ALLOWED
                 and (path.suffix in CODE_SUFFIXES
                      or kind == "created" and path.suffix in TEXT_SUFFIXES)
                 and not (read(path) or "").strip()]
        if not empty:
            return []
        verb = "is" if len(empty) == 1 else "are"
        return [f"{', '.join(sorted(empty))} {verb} empty: write its "
                "content, or delete it if it was a scratch file."]

    def protected_files(self, request: str,
                        changes: dict[Path, str]) -> list[str]:
        """Files the request says to leave alone, yet changed."""
        modified = [path for path, kind in changes.items()
                    if kind != "created"]
        touched: list[tuple[Path, str]] = []
        if KEEP_TESTS_RE.search(request):
            touched += [(path, "the request says not to change the tests")
                        for path in modified if is_test_file(path)]
        if TESTS_ASKED_RE.search(request) and not FIX_RE.search(request):
            touched += [(path, "you were asked to write tests, not to "
                         "change the code they test")
                        for path in modified if not is_test_file(path)
                        and path.suffix in CODE_SUFFIXES]
        for name in REFERENCE_RE.findall(request):
            touched += [(path, "it is the document the request implements")
                        for path in modified
                        if self.relative(path) == name.strip("./")]
        return [f"{self.relative(path)} was changed but {why}: put it back "
                "as it was." for path, why in dict(touched).items()]

    def leftover_names(self, request: str) -> list[str]:
        """For "rename A to B": the files still naming A."""
        found = []
        for old, new in RENAME_RE.findall(request):
            word = re.compile(rf"\b{re.escape(old)}\b")
            files = sorted(self.relative(path) for path in scan(self.root)
                           if path.suffix in SEARCH_SUFFIXES
                           and word.search(read(path) or ""))
            if files:
                found.append(f"{old} still appears in {', '.join(files)}: "
                             f"rename every occurrence to {new}, comments "
                             "included.")
        return found

    def invented_diff(self, answer: str,
                      changes: dict[Path, str]) -> list[str]:
        """A diff in the answer that the files do not hold."""
        changed = {self.relative(path) for path in changes}
        for block in DIFF_BLOCK_RE.findall(answer):
            text = ""
            for line in block.splitlines():
                if line.startswith("+++ "):
                    name = line[4:].strip().removeprefix("b/")
                    if name != "/dev/null" and name not in changed:
                        return [f"Your answer shows a diff of {name}, which "
                                "did not change this turn: never write a "
                                "diff yourself, print session_diff() and "
                                "copy it."]
                    text = read(self.root / name) or ""
                elif (line[:1] in ("+", " ") and line[1:].strip()
                        and not line.startswith("+++")):
                    # Added and context lines are both in the file now.
                    shown = line[1:].strip()
                    if shown not in text:
                        return [f"Your answer's diff shows {shown[:60]!r}, "
                                "which is not in the file: never write a "
                                "diff yourself, print session_diff() and "
                                "copy it."]
        return []


def failing_tests(output: str) -> str | None:
    """The end of a test run's output when it failed, "" when it passed,
    None when no test ran."""
    match = re.search(r"\(exit code (\d+)\)", output)
    if match is None:
        return ""
    if match.group(1) == "5":  # 5: no test collected
        return None
    lines = output.strip().splitlines()
    return "\n".join(lines[-TEST_OUTPUT_LINES:])
