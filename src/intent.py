"""What the user's message asks for: one short call to a fast model.

The kind of request decides how a turn runs: a check, a search or an
explanation only reads (without the sandbox), a change must change a file
before its answer is accepted, a general spoken question goes to a quick
model. Keyword patterns cannot tell "comment corriger ce bug ?" from
"corrige ce bug", nor what "oui, vas-y" agrees to. So a fast model reads
the message, with the last exchange for context, and answers in JSON.
For a short message, it also rewrites it: typos, speech-to-text slips
and broken sentences fixed, so that the model answering it reads a clear
request.

The patterns stay as the fallback: no key for the model, a network error,
a 429, a timeout, or a reply that is not the JSON asked for.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass

import httpx

from llm import make_llm
from schemas.models_config import ROLES

# Model reading the requests: the first available one of the "intent"
# role of models.json; FRIDAY_INTENT_MODEL names another one, or none
# (the patterns alone) when empty.
INTENT_MODEL_ENV = "FRIDAY_INTENT_MODEL"
INTENT_TIMEOUT_SECONDS = 6.0
# A local model may have to be loaded into memory first.
LOCAL_INTENT_TIMEOUT_SECONDS = 20.0
# gpt-oss reasons before it answers: its reasoning counts in max_tokens.
INTENT_MAX_TOKENS = 600
REWRITE_MAX_TOKENS = 1_000
# Longer messages, or ones holding code, are sent as written: a long one
# is rarely dashed off, and a rewrite could alter the code.
REWRITE_MAX_CHARS = 600
INTENT_REQUEST_CHARS = 2_000
INTENT_CONTEXT_CHARS = 600
KINDS = ("chat", "explain", "read", "run", "change")
IDENTIFIER = re.compile(r"[A-Za-z_]\w*")
JSON_OBJECT = re.compile(r"\{.*\}", re.DOTALL)

INTENT_PROMPT = """\
You classify the last message a user sent to a coding assistant working \
on their project. Read what the message asks for, not its keywords; use \
the previous exchange, when given, to understand a short reply ("oui, \
vas-y", "do it", "non, l'autre fichier"). Reply with one JSON object and \
nothing else:
{"kind": "...", "about_project": true|false, "keep_tests": true|false, \
"tests_only": true|false, "renames": [["old", "new"]], \
"references": ["path"]}

kind, exactly one of:
- "chat": greeting, thanks, small talk, a question about the assistant.
- "explain": explain, define or compare something, or ask how to do it \
("comment corriger ce bug ?", "c'est quoi un tuple ?"), without asking \
for it to be done.
- "read": check, review, judge or search something, in the project or on \
the web ("vérifie ce fichier", "qu'en penses-tu ?", "cherche la doc de \
httpx"), without asking for any change. Asking for an opinion is \
"read", never "chat".
- "run": run something without changing files: tests, a command, the \
program ("lance les tests", "run make").
- "change": create, edit, fix, rename, delete, build or finish something \
in the project ("corrige ce bug", "fais le projet du sujet", "regarde le \
sujet et code-le"). When a message asks both to look and to do, it is \
"change".

about_project: the message is about this project's files, code, tests or \
errors, not a general topic.
keep_tests: the message says not to modify the tests.
tests_only: the message asks to write or add tests, not to fix the code \
they test.
renames: each identifier the message asks to rename, with its new name.
references: the documents (.md, .pdf, .txt, .rst) the message asks to \
implement or follow, which must not be changed themselves.
"""

REWRITE_PROMPT = """\
Add one more key to the JSON object, "rewrite": the message rewritten \
so that the assistant understands it best. Fix the typos, the missing \
words, the speech-to-text slips and the broken grammar; make a vague \
reference explicit only when the previous exchange says what it is. \
Keep its language, its meaning and every request in it: add no \
requirement, no guess and no answer, and never drop a part. Keep file \
names, paths, identifiers, commands, numbers and quoted text exactly as \
written. Write it as the user, in the first person. "rewrite" is "" when \
the message is already clear.
"""


@dataclass(frozen=True)
class Intent:
    """What a request asks for; `source` tells who decided ("model" or
    "patterns")."""

    kind: str
    about_project: bool = False
    keep_tests: bool = False
    tests_only: bool = False
    renames: tuple[tuple[str, str], ...] = ()
    references: tuple[str, ...] = ()
    # The message rewritten clearly; "" to send it as written.
    rewrite: str = ""
    source: str = "patterns"

    @property
    def read_only(self) -> bool:
        """A check, a search or an explanation: the turn may only read."""
        return self.kind in ("explain", "read")

    @property
    def changes(self) -> bool:
        """The request asks for a change: some file must change."""
        return self.kind == "change"

    @property
    def general(self) -> bool:
        """An explanation of something general, not of the project."""
        return self.kind == "explain" and not self.about_project


def parse_intent(text: str) -> Intent | None:
    """The Intent in a model's reply, None when it holds no valid one."""
    match = JSON_OBJECT.search(text)
    if match is None:
        return None
    try:
        data = json.loads(match.group())
    except ValueError:
        return None
    if not isinstance(data, dict) or data.get("kind") not in KINDS:
        return None
    renames = tuple(
        (pair[0], pair[1]) for pair in data.get("renames") or []
        if isinstance(pair, list) and len(pair) == 2
        and all(isinstance(name, str) and IDENTIFIER.fullmatch(name)
                for name in pair))
    references = tuple(
        path for path in data.get("references") or []
        if isinstance(path, str) and path.strip())
    rewrite = data.get("rewrite")
    return Intent(
        kind=data["kind"],
        about_project=data.get("about_project") is True,
        keep_tests=data.get("keep_tests") is True,
        tests_only=data.get("tests_only") is True,
        renames=renames,
        references=references,
        rewrite=rewrite.strip() if isinstance(rewrite, str) else "",
        source="model",
    )


def rewritable(request: str) -> bool:
    """A message the intent model may rewrite: short, and without code."""
    return (len(request) <= REWRITE_MAX_CHARS and "```" not in request
            and "~~~" not in request)


def new_wording(request: str, rewrite: str) -> bool:
    """True when `rewrite` differs from `request` by more than spaces and
    case."""
    def squeeze(text: str) -> str:
        return " ".join(text.lower().split())

    return bool(rewrite) and squeeze(rewrite) != squeeze(request)


def intent_model(available: list[str]) -> str | None:
    """The model reading the requests, when it has a key and quota."""
    if INTENT_MODEL_ENV in os.environ:
        model = os.environ[INTENT_MODEL_ENV]
        return model if model and model in available else None
    return next((model for model in ROLES.get("intent", ())
                 if model in available), None)


def ask_intent(model: str, request: str, context: list[dict],
               rewrite: bool = False) -> tuple[Intent | None, int, int]:
    """The model's reading of `request`, None when it fails; also input
    and output tokens. `context` is the previous exchange; `rewrite` asks
    for the message rewritten too."""
    content = request[:INTENT_REQUEST_CHARS]
    if context:
        earlier = "\n".join(
            f"{message['role']}: {message['content'][:INTENT_CONTEXT_CHARS]}"
            for message in context)
        content = (f"Previous exchange:\n{earlier}\n\n"
                   f"Message to classify:\n{content}")
    llm = make_llm(model)
    llm.timeout = (INTENT_TIMEOUT_SECONDS if llm.needs_key
                   else LOCAL_INTENT_TIMEOUT_SECONDS)
    if not llm.needs_key:
        # A small local model keeps to the JSON asked for when forced.
        llm.extra_payload["response_format"] = {"type": "json_object"}
    if model.startswith("openai/gpt-oss"):
        llm.extra_payload["reasoning_effort"] = "low"
    prompt = INTENT_PROMPT + REWRITE_PROMPT if rewrite else INTENT_PROMPT
    try:
        result = llm(prompt, [{"role": "user", "content": content}],
                     max_tokens=(REWRITE_MAX_TOKENS if rewrite
                                 else INTENT_MAX_TOKENS))
    except (httpx.HTTPError, RuntimeError):
        return None, 0, 0
    return (parse_intent(result.text), result.input_tokens,
            result.output_tokens)


# The fallback: keyword patterns, in French and English.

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
    r"\b(?:expliqu\w*|c'est quoi|qu'est[- ]ce|que fai[ts]\b|[àa] quoi sert"
    r"|comment (?:ça |ca )?"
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


# An action verb that is a name in the code, not an order: after "la
# fonction", "the method"..., in backquotes or quotes, or called ("add(").
CODE_NAME_BEFORE_RE = re.compile(
    r"(?:\b(?:fonctions?|functions?|m[ée]thodes?|methods?|classes?"
    r"|modules?|variables?|commandes?|commands?|outils?|tools?|champs?"
    r"|fields?|attributs?|attributes?)\s+|[`'\"])$", re.I)
CODE_NAME_AFTER_RE = re.compile(r"^(?:\(|[`'\"]|_\w|\.\w)")


def code_name(request: str, match: re.Match[str]) -> bool:
    """True when the word `match` found is a name in the code."""
    before, after = request[:match.start()], request[match.end():]
    return (CODE_NAME_BEFORE_RE.search(before) is not None
            or CODE_NAME_AFTER_RE.match(after) is not None)


def asks_change(request: str) -> bool:
    """True when the request asks for a change of the project: an action
    verb that is neither a name in the code nor part of a "how to"
    question."""
    return any(HOW_TO_RE.search(request[:match.start()]) is None
               and not code_name(request, match)
               for match in ACTION_RE.finditer(request))


def pattern_intent(request: str) -> Intent:
    """The request read by the keyword patterns alone."""
    if asks_change(request):
        kind = "change"
    elif WORK_RE.search(request):
        # "fais", "termine": work, but not always on a file.
        kind = "run"
    elif EXPLAIN_RE.search(request) and not (REVIEW_RE.search(request)
                                             or SEARCH_RE.search(request)):
        kind = "explain"
    elif REVIEW_RE.search(request) or SEARCH_RE.search(request):
        kind = "read"
    else:
        kind = "chat"
    return Intent(
        kind=kind,
        about_project=PROJECT_RE.search(request) is not None,
        keep_tests=KEEP_TESTS_RE.search(request) is not None,
        tests_only=(TESTS_ASKED_RE.search(request) is not None
                    and FIX_RE.search(request) is None),
        renames=tuple(RENAME_RE.findall(request)),
        references=tuple(REFERENCE_RE.findall(request)),
    )
