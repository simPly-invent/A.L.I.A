"""Full-screen interface of friday: a holographic HUD, cyan on night blue.

A home screen (the arc reactor, the name, the prompt) turns into a session
view on the first message: a frame titled F.R.I.D.A.Y with its live state
(online, thinking, speaking, listening), the session title and tokens, the
conversation, the prompt box, and a footer with the project, the provider
and the voice. Tab switches agent (Build = tools, Chat = no tools), Ctrl+P
opens the command palette, `/` completes commands, Esc twice interrupts.
The agent turn runs in a worker thread; `display_func` events reach the UI
through `set_listener`. `/watch` (or Ctrl+W) opens the Mentor panel on the
right: another worker thread watches the project and comments on the
changes, the developer's and the agent's, while the conversation goes on.
"""
from __future__ import annotations

import ctypes
import os
import random
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import httpx
from rich.syntax import Syntax
from rich.text import Text
from textual import events, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Center, Horizontal, Vertical, VerticalScroll
from textual.css.query import NoMatches
from textual.message import Message
from textual.screen import ModalScreen
from textual.theme import Theme
from textual.widget import Widget
from textual.widgets import Input, Markdown, OptionList, Static, TextArea
from textual.widgets.option_list import Option

from llm import PROVIDERS, make_llm, spec_for_model
from llm.registry import has_key
from schemas.models_config import AUTHORIZED_LLM, ROLES
from schemas.tools.limits import (
    WATCH_COOLDOWN_SECONDS,
    WATCH_MAX_MODELS,
    WATCH_NOTES,
    WATCH_POLL_SECONDS,
    WATCH_QUIET_SECONDS,
    WATCH_RETRY_SECONDS,
)
from src import journal, latency, listen, speech
from src.ack import ack_model, write_ack
from src.agent_loop import provider_name
from src.chat_session import ChatSession, tool_calls
from src.display_func import clip_lines, farewell, greeting, set_listener
from src.voice_rewrite import rewriter
from src.watcher import RepoWatcher, review

VERSION = "0.1.0"

# Holographic HUD: cyan light on a night blue, amber for contrast.
BACKGROUND = "#07111c"
PANEL = "#0b1a2a"
ELEMENT = "#10243a"
TEXT = "#d8f3ff"
MUTED = "#5f8aa6"
SUBTLE = "#1c3550"
BORDER = "#1f4a6b"
PRIMARY = "#4fd1ff"
SECONDARY = "#38bdf8"
ACCENT = "#ffb547"
ERROR = "#ff5d73"
WARNING = "#ffb547"
SUCCESS = "#5df2c6"
INFO = "#7fe7ff"

AGENTS = {True: ("Build", PRIMARY), False: ("Chat", ACCENT)}

# The arc reactor: rays around a core, three lines.
REACTOR = (" ╲ │ ╱ ", "──", " ◉ ", "──", " ╱ │ ╲ ")
NAME = "F · R · I · D · A · Y"
MOTTO = "assistante logicielle intelligente et attentive"

COMMANDS = [
    ("/new", "nouvelle session"),
    ("/models", "choisir le modele"),
    ("/model_name", "affiche le modele utilise"),
    ("/agent", "agent Build : lit et modifie les fichiers"),
    ("/chat", "agent Chat : conversation sans outils"),
    ("/intense", "gros projets : plan, aucune limite, auto (on|off)"),
    ("/adaptive", "Claude selon la tache : haiku, sonnet, opus (on|off)"),
    ("/check", "verification du resultat (on|off)"),
    ("/rewrite", "reformule chaque message court avant envoi (on|off)"),
    ("/confirm", "demande ton accord avant chaque etape (on|off)"),
    ("/commands", "demande ton accord avant chaque commande systeme (on|off)"),
    ("/diagnostics", "erreurs du compilateur apres chaque edition (on|off)"),
    ("/tts", ("choisir le moteur de voix : kokoro, piper, xtts, pocket, "
              "supertonic")),
    ("/voice", ("voix on/off/piper/kokoro/xtts/pocket/supertonic : lit les "
                "réponses à voix haute, sauf le code")),
    ("/allow", "liste ou ajoute une commande toujours autorisee"),
    ("/disallow", "retire une commande toujours autorisee"),
    ("/diff", "ce que friday a modifie depuis le lancement"),
    ("/watch", "mentor : commente tes modifications en direct (on|off)"),
    ("/talk", "conversation au micro, reponse quand tu te tais (on|off)"),
    ("/ptt", "push-to-talk : /talk ecoute tant qu'espace est tenu (on|off)"),
    ("/undo", "annule les modifications de fichiers du dernier tour"),
    ("/history", "conversations passees, ou celles contenant un mot"),
    ("/resume", "reprend la conversation n de /history"),
    ("/keys", "rotation des cles API par provider"),
    ("/tokens", "tokens consommes et taille de l'historique"),
    ("/bench", "rate limits par modele et modeles encore valides"),
    ("/latence", "temps de reponse des derniers tours, etape par etape"),
    ("/help", "liste des commandes"),
    ("/exit", "quitter"),
]
ALIASES = {"/clear": "/new", "/quit": "/exit", "/model": "/models",
           "/latency": "/latence"}

PLACEHOLDERS = [
    'Ask anything... "Ajoute des tests pour le parser"',
    'Ask anything... "Explique-moi ce projet"',
    'Ask anything... "Corrige le TODO dans src/"',
    'Ask anything... "Pourquoi ce test echoue ?"',
]
TIPS = [
    ("Tab", " pour basculer entre les agents Build et Chat"),
    ("Ctrl+P", " ouvre la palette de commandes"),
    ("/models", " pour changer de modele"),
    ("/diff", " montre ce que friday a modifie"),
    ("Shift+Enter", " ou Ctrl+J insere une nouvelle ligne"),
    ("Esc Esc", " interrompt le tour en cours"),
    ("Ctrl+W", " ouvre le mentor qui commente tes modifications"),
]
TOOL_ICONS = [
    (("read", "cat", "view", "get"), "→"),
    (("write", "edit", "patch", "replace", "create"), "←"),
    (("delete", "remove"), "✗"),
    (("list", "glob", "find", "search", "grep", "tree"), "✱"),
    (("run", "shell", "command", "bash"), "$"),
    (("web", "fetch", "http", "url"), "%"),
]
WATCH_SHOWN_FILES = 4
ERROR_PREFIXES = ("[provider error", "[turn stopped", "[turn interrupted")
SPINNER_WIDTH = 8
VOICE_BAR_WIDTH = 40
# /talk panel: label and color per microphone state, level meter scale.
TALK_STATES = {
    "loading": ("chargement de l'écoute", MUTED),
    "opening": ("micro en préparation, attends", WARNING),
    "listening": ("j'écoute", SUCCESS),
    "hearing": ("je t'entends", WARNING),
    "transcribing": ("transcription", PRIMARY),
    "paused": ("friday répond", MUTED),
    "guarding": ("friday répond · parle pour la couper", MUTED),
    "waiting": ("espace pour parler", MUTED),
    "pushing": ("friday répond · espace pour la couper", MUTED),
    "error": ("micro indisponible", ERROR),
}
TALK_LEVEL_WIDTH = 20
# Push-to-talk: the terminal sends no key release, only the key again
# while it is held (key repeat). Two spaces closer than this are a key
# held; none for this long after, it was let go. A space alone, after
# the one that opened the microphone, closes it (a tap: press to speak,
# press again to send).
PTT_REPEAT_SECONDS = 0.3
# Under an answer cut off (Esc Esc, or spoken over in /talk).
CUT_SHOWN = "coupée : la suite n'a pas été entendue"
REVEAL_MIN_SECONDS = 0.05
# A spoken passage is written in this share of its reading time: the text
# runs a little ahead of the voice.
REVEAL_PACE = 0.85
HISTORY_SHOWN = 15
# Spoken when /talk starts, after the greeting of the time of day.
TALK_GREETING = "Comment puis-je vous aider ?"
TALK_FULL_LEVEL = 0.15
# A spoken message still unanswered aloud after this long gets a short
# acknowledgment written for it (src/ack.py): friday heard. Ready later,
# it is still said up to ACK_LATEST_SECONDS after the message; past
# that, nothing is said.
ACK_DELAY_SECONDS = 1.2
ACK_LATEST_SECONDS = 4.0
# Acknowledgments given to the model, for the next one not to repeat them.
RECENT_ACKS = 3
# Shown next to the spinner while the turn runs, one every WORD_SECONDS.
THINKING_WORDS = [
    "Marinating", "Reflexion", "Cooking", "Solving", "Pondering",
    "Brewing", "Mijotage", "Cogitating", "Tinkering", "Deliberating",
    "Fucking", "Linting", "Fisting", "J'aime mon createur", "Noapascaling",
    "Fmaudhuing", "Tgascing", "Me fait pas confiance vraiment"
]
WORD_SECONDS = 3.0
INTERRUPT_WINDOW_SECONDS = 3.0
STEP_OUTPUT_LINES = 6
APPROVE_CODE_LINES = 30


def blend(color: str, amount: float, base: str = BACKGROUND) -> str:
    """`color` faded towards `base`: amount 1 keeps it, 0 gives `base`."""
    rgb = [int(color[i:i + 2], 16) for i in (1, 3, 5)]
    back = [int(base[i:i + 2], 16) for i in (1, 3, 5)]
    mixed = [round(b + (c - b) * amount) for c, b in zip(rgb, back)]
    return "#" + "".join(f"{value:02x}" for value in mixed)


def reactor(frame: int, color: str, active: bool) -> list[Text]:
    """The arc reactor's three lines: its rays pulse while `active`."""
    pulse = (frame % 16) / 8
    glow = 0.45 + 0.55 * (2 - pulse if pulse > 1 else pulse) if active else 0.4
    ray, core = blend(color, glow), color if active else blend(color, 0.7)
    top, left, middle, right, bottom = REACTOR
    lines = [Text(top, style=ray), Text(), Text(bottom, style=ray)]
    lines[1].append(left, style=ray)
    lines[1].append(middle, style=f"bold {core}")
    lines[1].append(right, style=ray)
    return lines


def logo() -> Text:
    """The home screen's logo: the reactor, the name, a status line."""
    text = Text(justify="center")
    for line in reactor(0, PRIMARY, active=True):
        text.append_text(line)
        text.append("\n")
    text.append(f"\n{NAME}\n", style=f"bold {PRIMARY}")
    text.append(f"─── {MOTTO} ───\n\n", style=MUTED)
    text.append(greeting(), style=TEXT)
    return text


def user_line(text: str, color: str = PRIMARY) -> Static:
    """The user's message: a chevron in the agent's color, then the text."""
    line = Text("› ", style=f"bold {color}")
    line.append(text, style=TEXT)
    return Static(line, classes="user")


def keys_hint(*pairs: tuple[str, str]) -> Text:
    """`key action` pairs, key in text color, action muted."""
    text = Text(justify="right")
    for i, (key, action) in enumerate(pairs):
        if i:
            text.append("  ")
        text.append(key, style=TEXT)
        text.append(f" {action}", style=MUTED)
    return text


def hide_models(text: str) -> str:
    """`text` with the model names replaced: only /model_name shows them."""
    for model in sorted(AUTHORIZED_LLM, key=len, reverse=True):
        text = text.replace(model, "modele")
    return text


def tool_icon(name: str) -> str:
    for words, icon in TOOL_ICONS:
        if any(word in name for word in words):
            return icon
    return "⚙"


def voice_name(enabled: bool) -> str:
    """The voice reading the answers, for the footer."""
    engine = speech.tts_command() if enabled else None
    if engine is None:
        return "off"
    return {"xtts": speech.xtts_voice(), "piper": "Pierre"}.get(engine, engine)


def project_location(root: Path) -> str:
    """`~/path:branch`, like the opencode footer."""
    home = str(Path.home())
    path = str(root)
    if path.startswith(home):
        path = "~" + path[len(home):]
    try:
        branch = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=root,
            capture_output=True, text=True, timeout=2, check=False,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        branch = ""
    return f"{path}:{branch}" if branch else path


def new_reveal() -> dict[str, Any]:
    """No spoken answer being written: its widget, its full text and meta
    line once the turn ended, how much is shown, and the stretch being
    written (from, to, since, seconds)."""
    return {"widget": None, "answer": None, "meta": None, "shown": 0,
            "from": 0, "to": 0, "since": 0.0, "seconds": 1.0}


def interrupt_thread(thread_id: int) -> None:
    """Raise KeyboardInterrupt in the thread running the agent turn."""
    ctypes.pythonapi.PyThreadState_SetAsyncExc(
        ctypes.c_ulong(thread_id), ctypes.py_object(KeyboardInterrupt))


class PromptInput(TextArea):
    """Prompt text area: Enter sends, Shift+Enter / Ctrl+J add a line."""

    class Submitted(Message):
        def __init__(self, text: str) -> None:
            super().__init__()
            self.text = text

    def __init__(self, area: PromptArea) -> None:
        self.default_placeholder = random.choice(PLACEHOLDERS)
        super().__init__(placeholder=self.default_placeholder,
                         compact=True, soft_wrap=True, tab_behavior="focus")
        self.area = area
        self.history_index: int | None = None

    def check_consume_key(self, key: str, character: str | None) -> bool:
        """Space is left to the app's push_talk binding in /ptt: Textual
        drops any binding whose key the focused text area would type,
        priority or not."""
        if key == "space" and self.app.check_action("push_talk", ()):
            return False
        return super().check_consume_key(key, character)

    async def _on_key(self, event: events.Key) -> None:
        area = self.area
        app: FridayApp = self.app  # type: ignore[assignment]
        key = event.key
        handled = True
        if area.completing and key in ("up", "down"):
            area.move_completion(-1 if key == "up" else 1)
        elif area.completing and key in ("tab", "enter"):
            area.accept_completion(run=key == "enter")
        elif area.completing and key == "escape":
            area.hide_completion()
        elif key == "enter":
            text = self.text.strip()
            if text:
                self.post_message(self.Submitted(text))
        elif key in ("shift+enter", "ctrl+j"):
            self.insert("\n")
        elif key == "tab":
            app.action_switch_agent()
        elif key == "right" and not self.text and app.session.suggestion:
            self.load_text(app.session.suggestion)
            self.move_cursor(self.document.end)
        elif key == "up" and self.cursor_location[0] == 0:
            self.browse_history(-1)
        elif (key == "down"
              and self.cursor_location[0] == self.document.line_count - 1):
            self.browse_history(1)
        else:
            handled = False
        if handled:
            event.stop()
            event.prevent_default()
            return
        await super()._on_key(event)

    def browse_history(self, step: int) -> None:
        history: list[str] = self.app.prompt_history  # type: ignore
        if not history:
            return
        index = (len(history) if self.history_index is None
                 else self.history_index) + step
        if index >= len(history):
            self.history_index = None
            self.load_text("")
            return
        self.history_index = max(index, 0)
        self.load_text(history[self.history_index])
        self.move_cursor(self.document.end)


class PromptArea(Vertical):
    """Completion list, prompt box (input + agent line) and key hints."""

    def compose(self) -> ComposeResult:
        yield OptionList(id="complete")
        with Vertical(classes="box"):
            yield PromptInput(self)
            yield Static(classes="agentline")
        yield Static(classes="voiceload")
        yield Static(classes="listening")
        with Horizontal(classes="hints"):
            yield Static(classes="hint-left")
            yield Static(classes="hint-right")

    @property
    def input(self) -> PromptInput:
        return self.query_one(PromptInput)

    @property
    def completion(self) -> OptionList:
        return self.query_one("#complete", OptionList)

    @property
    def completing(self) -> bool:
        return self.completion.display

    def on_mount(self) -> None:
        self.completion.display = False
        self.refresh_status()

    def show_overlay(self, progress: tuple[float, str] | None,
                     listening: Text | None) -> None:
        """In place of the prompt box: the voice warm-up bar while it
        warms up (progress), else the /talk panel (listening), else
        nothing, the box is back."""
        load = self.query_one(".voiceload", Static)
        panel = self.query_one(".listening", Static)
        load.display = progress is not None
        panel.display = progress is None and listening is not None
        self.query_one(".box").display = not (load.display or panel.display)
        if panel.display and listening is not None:
            panel.update(listening)
        if progress is None:
            return
        fraction, step = progress
        filled = round(fraction * VOICE_BAR_WIDTH)
        bar = Text()
        bar.append("voix  ", style=f"bold {PRIMARY}")
        bar.append("█" * filled, style=PRIMARY)
        bar.append("░" * (VOICE_BAR_WIDTH - filled), style=SUBTLE)
        bar.append(f"  {int(fraction * 100)}%", style=TEXT)
        bar.append(f"\n{step}…", style=MUTED)
        load.update(bar)

    def refresh_status(self) -> None:
        app: FridayApp = self.app  # type: ignore[assignment]
        session = app.session
        name, color = AGENTS[session.use_tools]
        line = Text()
        line.append(name, style=f"bold {color}")
        if session.intense:
            line.append("  INTENSE · AUTO", style=f"bold {WARNING}")
        if session.adaptive:
            line.append(f"  ADAPTATIF · {session.level}", style=f"bold {color}")
        if session.confirm_steps:
            line.append("  confirmation", style=WARNING)
        self.query_one(".agentline", Static).update(line)
        hints = [("tab", "switch agent"), ("ctrl+p", "commands")]
        if session.suggestion:
            hints.insert(0, ("→", "suggestion"))
        self.query_one(".hint-right", Static).update(keys_hint(*hints))
        self.input.placeholder = (f"→ {session.suggestion}"
                                  if session.suggestion
                                  else self.input.default_placeholder)
        self.query_one(".hint-left", Static).update(app.busy_hint())

    def on_text_area_changed(self, event: TextArea.Changed) -> None:
        text = event.text_area.text
        if text.startswith("/") and " " not in text and "\n" not in text:
            matches = [(name, help_) for name, help_ in COMMANDS
                       if name.startswith(text)]
            if matches:
                self.show_completion(matches)
                return
        self.hide_completion()

    def show_completion(self, matches: list[tuple[str, str]]) -> None:
        width = max(len(name) for name, _ in COMMANDS) + 3
        options = []
        for name, help_ in matches:
            label = Text(name.ljust(width), style=TEXT)
            label.append(help_, style=MUTED)
            options.append(Option(label, id=name))
        completion = self.completion
        completion.clear_options()
        completion.add_options(options)
        completion.highlighted = 0
        completion.display = True

    def hide_completion(self) -> None:
        self.completion.display = False

    def move_completion(self, step: int) -> None:
        completion = self.completion
        if step < 0:
            completion.action_cursor_up()
        else:
            completion.action_cursor_down()

    def accept_completion(self, run: bool) -> None:
        completion = self.completion
        index = completion.highlighted
        self.hide_completion()
        if index is None:
            return
        name = completion.get_option_at_index(index).id or ""
        if run:
            self.input.load_text("")
            self.input.post_message(PromptInput.Submitted(name))
        else:
            self.input.load_text(name + " ")
            self.input.move_cursor(self.input.document.end)

    def on_option_list_option_selected(
            self, event: OptionList.OptionSelected) -> None:
        event.stop()
        self.accept_completion(run=True)


class SelectDialog(ModalScreen[str | None]):
    """opencode-style dialog: title, search field, filtered options."""

    BINDINGS = [
        Binding("escape", "dismiss(None)", show=False),
        Binding("up", "move(-1)", show=False),
        Binding("down", "move(1)", show=False),
    ]

    def __init__(self, title: str,
                 items: list[tuple[str | None, Text]]) -> None:
        """`items`: (id, label); a None id is a group header."""
        super().__init__()
        self.title_text = title
        self.items = items

    def compose(self) -> ComposeResult:
        with Vertical(id="dialog"):
            with Horizontal(id="dialog-title"):
                yield Static(Text(self.title_text, style=f"bold {TEXT}"))
                yield Static(Text("esc", style=MUTED, justify="right"))
            yield Input(placeholder="Search", compact=True)
            yield OptionList()

    def on_mount(self) -> None:
        self.fill("")

    def fill(self, query: str) -> None:
        options = self.query_one(OptionList)
        options.clear_options()
        query = query.lower()
        pending_header: Option | None = None
        first: int | None = None
        for item_id, label in self.items:
            if item_id is None:
                pending_header = Option(label, disabled=True)
                continue
            if query and query not in label.plain.lower():
                continue
            if pending_header is not None:
                options.add_option(pending_header)
                pending_header = None
            options.add_option(Option(label, id=item_id))
            if first is None:
                first = options.option_count - 1
        options.highlighted = first

    def on_input_changed(self, event: Input.Changed) -> None:
        self.fill(event.value)

    def on_input_submitted(self, event: Input.Submitted) -> None:
        options = self.query_one(OptionList)
        if options.highlighted is not None:
            self.dismiss(options.get_option_at_index(options.highlighted).id)

    def on_option_list_option_selected(
            self, event: OptionList.OptionSelected) -> None:
        self.dismiss(event.option.id)

    def action_move(self, step: int) -> None:
        options = self.query_one(OptionList)
        if step < 0:
            options.action_cursor_up()
        else:
            options.action_cursor_down()


class ApproveDialog(ModalScreen[str | None]):
    """Step about to run: Enter runs it, a typed instruction or Esc refuses.
    """

    BINDINGS = [Binding("escape", "dismiss('')", show=False)]

    def __init__(self, code: str) -> None:
        super().__init__()
        self.code = code

    def compose(self) -> ComposeResult:
        with Vertical(id="dialog"):
            with Horizontal(id="dialog-title"):
                yield Static(Text("Executer cette etape ?",
                                  style=f"bold {TEXT}"))
                yield Static(Text("esc refuse", style=MUTED, justify="right"))
            with VerticalScroll(id="approve-code"):
                yield Static(Syntax(
                    clip_lines(self.code, APPROVE_CODE_LINES), "python",
                    theme="monokai", background_color=ELEMENT,
                    word_wrap=True))
            yield Input(placeholder="Entree pour executer, t pour toujours "
                        "autoriser ces commandes, ou une consigne pour "
                        "refuser", compact=True)

    def on_mount(self) -> None:
        self.query_one(Input).focus()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        reply = event.value.strip()
        self.dismiss(reply or None)


class WatchPanel(Vertical):
    """Mentor panel: a title line, then the remarks, newest last."""

    def compose(self) -> ComposeResult:
        yield Static(id="watch-title")
        yield VerticalScroll(id="watch-notes")

    def on_mount(self) -> None:
        self.set_status("demarrage")

    def set_status(self, status: str, color: str = MUTED) -> None:
        title = Text()
        title.append("◆ ", style=SUCCESS)
        title.append("Mentor", style=f"bold {TEXT}")
        title.append(f"  {status}", style=color)
        self.query_one("#watch-title", Static).update(title)

    def add_note(self, files: list[str], text: str, error: bool = False,
                 author: str = "") -> None:
        notes = self.query_one("#watch-notes", VerticalScroll)
        meta = Text()
        meta.append(time.strftime("%H:%M "), style=MUTED)
        if author:
            meta.append(f"{author} ", style=SECONDARY if author.startswith(
                "agent") else ACCENT)
        shown = ", ".join(files[:WATCH_SHOWN_FILES]) or "projet"
        if len(files) > WATCH_SHOWN_FILES:
            shown += f" +{len(files) - WATCH_SHOWN_FILES}"
        meta.append(shown, style=INFO)
        widgets: list[Widget] = [Static(meta, classes="note-meta")]
        if error:
            widgets.append(Static(Text(text, style=ERROR), classes="note"))
        else:
            widgets.append(Markdown(text, classes="note"))
        notes.mount(*widgets)
        notes.scroll_end(animate=False)


class FridayApp(App[None]):
    """The friday TUI."""

    CSS = f"""
    Screen {{ background: {BACKGROUND}; color: {TEXT}; layers: base; }}
    #main {{ height: 1fr; }}
    #left {{ width: 1fr; height: 1fr; }}
    #watch {{ width: 42%; min-width: 32; max-width: 72; height: 1fr;
             display: none; background: {PANEL}; padding: 1 2;
             margin: 1 2 0 0; border-left: outer {SUCCESS}; }}
    #watch-title {{ height: 1; margin-bottom: 1; }}
    #watch-notes {{ height: 1fr; scrollbar-size: 1 1;
                   scrollbar-color: {BORDER}; scrollbar-background: {PANEL}; }}
    #watch-notes .note-meta {{ height: 1; }}
    #watch-notes .note {{ background: {PANEL}; margin: 0 0 1 0; padding: 0; }}
    #watch-notes MarkdownFence {{ background: {ELEMENT}; }}
    #home {{ height: 1fr; align: center middle; }}
    #logo {{ width: auto; height: 6; margin-bottom: 2; }}
    #home PromptArea {{ width: 76; max-width: 100%; height: auto; }}
    #tip {{ width: 76; max-width: 100%; margin-top: 1; padding: 0 2; }}
    #session {{ height: 1fr; display: none; margin: 1 1 0 1;
               border: round {BORDER}; border-title-color: {PRIMARY};
               border-title-style: bold; border-subtitle-color: {MUTED};
               border-subtitle-align: right; }}
    #header {{ height: 1; margin: 0 1; padding: 0 1;
              border-bottom: solid {SUBTLE}; height: 2; }}
    #title {{ width: 1fr; }}
    #stats {{ width: auto; }}
    #messages {{ height: 1fr; padding: 1 2 0 2; scrollbar-size: 1 1;
                scrollbar-color: {BORDER}; scrollbar-background: {BACKGROUND};
                scrollbar-color-hover: {MUTED};
                scrollbar-color-active: {MUTED}; }}
    #session PromptArea {{ height: auto; margin: 0 2; }}
    PromptArea #complete {{ height: auto; max-height: 10; background: {PANEL};
                            border: none; padding: 0 1; margin-bottom: 0; }}
    PromptArea .box {{ height: auto; background: {PANEL}; padding: 0 1;
                       border: round {BORDER}; }}
    PromptArea .box:focus-within {{ border: round {PRIMARY}; }}
    PromptArea PromptInput {{ height: auto; max-height: 10;
                              background: {PANEL}; border: none; padding: 0; }}
    PromptArea PromptInput:focus {{ border: none; }}
    PromptArea PromptInput .text-area--placeholder {{ color: {MUTED}; }}
    PromptArea PromptInput .text-area--cursor-line {{ background: {PANEL}; }}
    PromptArea .agentline {{ height: 1; margin-top: 1; }}
    PromptArea .listening {{ height: auto; background: {PANEL}; padding: 0 1;
                             display: none; border: round {PRIMARY}; }}
    PromptArea .voiceload {{ height: auto; background: {PANEL}; padding: 0 1;
                             display: none; border: round {BORDER}; }}
    PromptArea .hints {{ height: 1; margin-top: 1; }}
    PromptArea .hint-left {{ width: 1fr; }}
    PromptArea .hint-right {{ width: auto; }}
    #footer {{ height: 1; padding: 0 2; margin-top: 1; }}
    #location {{ width: 1fr; color: {MUTED}; }}
    #status {{ width: auto; }}
    .user {{ padding: 0 1; margin: 1 0; }}
    .assistant {{ background: {BACKGROUND}; padding: 0 2; margin: 0 0 0 1;
                 border-left: tall {BORDER}; }}
    .assistant MarkdownFence {{ background: {PANEL}; }}
    .meta {{ padding: 0 2; margin: 0 0 1 1; }}
    .tool {{ padding: 0 3; }}
    .block {{ background: {PANEL}; padding: 1 2; margin: 0 3 1 3; }}
    .notice {{ background: {PANEL}; padding: 0 2; margin: 0 3 1 3;
               border-left: outer {WARNING}; }}
    .error {{ background: {PANEL}; padding: 1 2; margin: 0 0 1 0;
              border-left: outer {ERROR}; }}
    .system {{ background: {PANEL}; padding: 1 2; margin-bottom: 1;
               border-left: outer {BORDER}; }}
    SelectDialog {{ align: center middle; background: rgba(0,0,0,0.6); }}
    #dialog {{ width: 70; max-width: 90%; height: auto; max-height: 80%;
              background: {PANEL}; padding: 1 2; }}
    #dialog-title {{ height: 1; margin-bottom: 1; }}
    #dialog-title Static {{ width: 1fr; }}
    #dialog-title Static:last-child {{ width: auto; }}
    OptionList {{ color: {TEXT}; }}
    OptionList > .option-list--option-highlighted,
    OptionList:focus > .option-list--option-highlighted {{
        background: {PRIMARY}; color: {BACKGROUND}; text-style: bold; }}
    #dialog Input {{ background: {PANEL}; margin-bottom: 1; padding: 0; }}
    ApproveDialog {{ align: center middle; background: rgba(0,0,0,0.6); }}
    #approve-code {{ height: auto; max-height: 24; margin-bottom: 1;
                     background: {ELEMENT}; padding: 0 1; }}
    #dialog OptionList {{ height: auto; max-height: 20; background: {PANEL};
                         border: none; padding: 0; }}
    """

    BINDINGS = [
        Binding("ctrl+p", "palette", show=False, priority=True),
        Binding("ctrl+c", "ctrl_c", show=False, priority=True),
        Binding("escape", "interrupt", show=False),
        Binding("pageup", "scroll(-1)", show=False),
        Binding("pagedown", "scroll(1)", show=False),
        Binding("ctrl+n", "command('/new')", show=False),
        Binding("ctrl+w", "toggle_watch", show=False, priority=True),
        Binding("ctrl+t", "command('/talk')", show=False, priority=True),
        Binding("space", "push_talk", show=False, priority=True),
    ]

    def __init__(self, session: ChatSession) -> None:
        super().__init__()
        self.session = session
        self.prompt_history: list[str] = []
        self.busy = False
        self.turn_thread: int | None = None
        self.turn_started = 0.0
        # The acknowledgment of the spoken turn, once written and
        # synthesized, and whether its time came before it was ready.
        self.ack_command: list[str] | None = None
        self.ack_due = False
        # The last acknowledgments said, for the next one to differ.
        self.recent_acks: list[str] = []
        self.turn_agent = AGENTS[True]
        self.escape_at = 0.0
        self.spinner_frame = 0
        self.word_offset = 0
        self.title_set = False
        self.location = project_location(session.root)
        # Overlays replacing the prompt: voice warm-up bar, /talk panel.
        self.overlay = False
        self.talk: listen.Listener | None = None
        self.talk_text = ""
        # Push-to-talk (/ptt): whether /talk uses it, when the last space
        # came, whether the space is held (key repeat), whether a space
        # awaits to be told a tap from the first repeat.
        self.talk_ptt = listen.ptt_default()
        self.ptt_last = 0.0
        self.ptt_holding = False
        self.ptt_pending = False
        # The conversations /history listed last, for /resume.
        self.listed: list[Path] = []
        # A spoken answer being written as it is read (tick_reveal).
        self.turn_spoken = False
        self.reveal = new_reveal()
        # How far the spoken answer is read (progress): read up to, then
        # the part playing, up to, since when and for how long.
        self.read_marks: tuple[int, int, float, float] = (0, 0, 0.0, 0.0)
        # The running turn was cut off by the user (cut_off): what they
        # heard of its answer, None when unknown; the message said over
        # friday, sent once the cut turn ended; whether the message being
        # said began over her.
        self.cutting = False
        self.cut_said: str | None = None
        self.pending_message: str | None = None
        self.barge_message = False
        self.main_thread = threading.get_ident()
        # Mentor panel: set to stop its thread; watch_turn_done asks it for
        # the summary of the agent's turn that just ended.
        self.watch_stop: threading.Event | None = None
        self.watch_turn_done = False
        self.watch_notes: list[str] = []
        # Model -> when the mentor may try it again after a failure.
        self.watch_down: dict[str, float] = {}
        session.approve = self.approve_step
        self.voice = speech.AnswerVoice(
            lambda: session.voice,
            rewriter(session.available_models,
                     lambda: session.conf.model_name))
        session.on_answer = self.voice.heard

    def compose(self) -> ComposeResult:
        key, rest = random.choice(TIPS)
        tip = Text()
        tip.append("● ", style=WARNING)
        tip.append("Tip ", style=f"bold {TEXT}")
        tip.append(key, style=TEXT)
        tip.append(rest, style=MUTED)
        with Horizontal(id="main"):
            with Vertical(id="left"):
                with Vertical(id="home"):
                    with Center():
                        yield Static(logo(), id="logo")
                    with Center():
                        yield PromptArea(id="home-prompt")
                    with Center():
                        yield Static(tip, id="tip")
                with Vertical(id="session"):
                    with Horizontal(id="header"):
                        yield Static(id="title")
                        yield Static(id="stats")
                    yield VerticalScroll(id="messages")
                    yield PromptArea(id="session-prompt")
            yield WatchPanel(id="watch")
        with Horizontal(id="footer"):
            yield Static(id="location")
            yield Static(id="status")

    def on_mount(self) -> None:
        self.register_theme(Theme(
            name="opencode", primary=PRIMARY, secondary=SECONDARY,
            accent=ACCENT, warning=WARNING, error=ERROR, success=SUCCESS,
            foreground=TEXT, background=BACKGROUND, surface=PANEL,
            panel=ELEMENT, dark=True))
        self.theme = "opencode"
        self.refresh_status()
        self.query_one("#home-prompt", PromptArea).input.focus()
        self.set_interval(0.08, self.tick)
        set_listener(self.listener)

    def on_unmount(self) -> None:
        set_listener(None)
        if self.talk is not None:
            self.talk.stop()
        if self.watch_stop is not None:
            self.watch_stop.set()

    # -- layout -----------------------------------------------------------

    @property
    def in_session(self) -> bool:
        return bool(self.query_one("#session").display)

    @property
    def messages(self) -> VerticalScroll:
        return self.query_one("#messages", VerticalScroll)

    def open_session(self) -> None:
        if self.in_session:
            return
        self.query_one("#home").display = False
        self.query_one("#session").display = True
        self.query_one("#session-prompt", PromptArea).input.focus()

    def close_session(self) -> None:
        self.messages.remove_children()
        self.title_set = False
        self.query_one("#session").display = False
        self.query_one("#home").display = True
        self.query_one("#home-prompt", PromptArea).input.focus()

    def add(self, *widgets: Widget) -> None:
        self.open_session()
        self.messages.mount(*widgets)
        self.messages.scroll_end(animate=False)

    def system(self, content: Any) -> None:
        self.add(Static(content, classes="system"))

    def error(self, text: str) -> None:
        self.add(Static(Text(text, style=TEXT), classes="error"))

    def refresh_status(self) -> None:
        for area in self.query(PromptArea):
            area.refresh_status()
        session = self.session
        tokens = session.session_in + session.session_out
        stats = Text()
        stats.append(f"{tokens:,} tokens", style=TEXT)
        cached = getattr(session, "cached_in", 0)
        if cached:
            stats.append(f" (dont {cached:,} en cache)", style=MUTED)
        context = getattr(session, "last_context", 0)
        if context:
            stats.append(f"  contexte {context:,}", style=MUTED)
        stats.append(f"  ~{session.history_tokens():,} en mémoire",
                     style=MUTED)
        self.query_one("#stats", Static).update(stats)
        location = Text(self.location, style=MUTED)
        provider = provider_name(session.conf.model_name)
        if provider:
            location.append(f" · {provider}", style=MUTED)
        location.append(" · voix ▸ ", style=MUTED)
        location.append(voice_name(session.voice), style=PRIMARY)
        self.query_one("#location", Static).update(location)
        status = Text()
        status.append("◉ ", style=SUCCESS)
        status.append("MCP", style=TEXT)
        status.append(f"  v{VERSION}", style=MUTED)
        self.query_one("#status", Static).update(status)

    def refresh_frame(self) -> None:
        """The frame's title, and its live state on the right (not while
        a dialog covers the screen)."""
        frames = self.query("#session")
        if not frames:
            return
        frame = frames.first()
        frame.border_title = "F.R.I.D.A.Y"
        talk = self.talk
        state = ("◉ parle" if speech.speaking() else
                 "◉ réfléchit" if self.busy else
                 "◉ écoute" if talk is not None and not talk.paused else
                 "◉ en ligne")
        if frame.border_subtitle != state:
            frame.border_subtitle = state

    def set_title(self, text: str) -> None:
        if self.title_set:
            return
        self.title_set = True
        first = text.splitlines()[0]
        if len(first) > 60:
            first = first[:57] + "..."
        title = Text()
        title.append("▸ ", style=f"bold {PRIMARY}")
        title.append(first, style=f"bold {TEXT}")
        self.query_one("#title", Static).update(title)

    # -- spinner and hints ------------------------------------------------

    def busy_hint(self) -> Text:
        if not self.busy:
            return Text()
        text = self.spinner()
        elapsed = time.monotonic() - self.turn_started
        word = THINKING_WORDS[(self.word_offset + int(elapsed // WORD_SECONDS))
                              % len(THINKING_WORDS)]
        text.append(f" {word}…", style=self.turn_agent[1])
        text.append(f" ({int(elapsed)}s)", style=MUTED)
        text.append("  ")
        if time.monotonic() - self.escape_at < INTERRUPT_WINDOW_SECONDS:
            text.append("esc", style=WARNING)
            text.append(" again to interrupt", style=WARNING)
        else:
            text.append("esc", style=TEXT)
            text.append(" interrupt", style=MUTED)
        return text

    def spinner(self) -> Text:
        """opencode's scanning blocks, in the agent color."""
        span = SPINNER_WIDTH * 2 - 2
        frame = self.spinner_frame % span
        head = frame if frame < SPINNER_WIDTH else span - frame
        forward = frame < SPINNER_WIDTH
        color = self.turn_agent[1]
        text = Text()
        for cell in range(SPINNER_WIDTH):
            distance = (head - cell) if forward else (cell - head)
            if 0 <= distance < 4:
                text.append("▰", style=blend(color, 1 - distance * 0.25))
            else:
                text.append("▱", style=SUBTLE)
        return text

    def tick(self) -> None:
        self.spinner_frame += 1
        try:
            self.refresh_overlay()
            self.tick_reveal()
            self.refresh_frame()
        except NoMatches:  # the timer fired while the app is closing
            return
        if not self.busy:
            return
        hint = self.busy_hint()
        for area in self.query(PromptArea):
            area.query_one(".hint-left", Static).update(hint)

    def refresh_overlay(self) -> None:
        """Warm-up bar or /talk panel in place of the prompt, the prompt
        back after them; the microphone is muted while friday thinks,
        speaks or its voice warms up."""
        progress = speech.warming()
        talk = self.talk
        if talk is not None:
            active = speech.speaking() or self.busy
            # While friday thinks or speaks, speaking over her cuts her
            # off (barge_in); FRIDAY_BARGE=off mutes the microphone.
            barge = listen.barge_enabled()
            talk.paused = progress is not None or (
                active and not barge and not talk.ptt)
            talk.guarding = active and (barge or talk.ptt)
            self.check_ptt_release(talk)
            if talk.state == "error":
                self.notify(f"micro : {talk.error}", severity="error")
                self.set_talk(False)
                talk = None
        if progress is None and talk is None and not self.overlay:
            return
        listening = self.talk_view(talk) if talk is not None else None
        done = self.overlay and progress is None and talk is None
        self.overlay = progress is not None or talk is not None
        for area in self.query(PromptArea):
            area.show_overlay(progress, listening)
        if done:
            prompt = "#session-prompt" if self.in_session else "#home-prompt"
            self.query_one(prompt, PromptArea).input.focus()

    def talk_view(self, talk: listen.Listener) -> Text:
        """The /talk panel: the reactor beside the state and the
        microphone level, then the transcript and the keys."""
        state = ("paused" if talk.paused else
                 ("pushing" if talk.ptt else "guarding")
                 if talk.guarding and not talk.barged else
                 "waiting" if talk.ptt and not talk.held
                 and talk.state in ("listening", "hearing") else
                 talk.state)
        label, color = TALK_STATES[state]
        if speech.speaking():
            color = ACCENT
        filled = min(TALK_LEVEL_WIDTH, round(talk.level / TALK_FULL_LEVEL
                                             * TALK_LEVEL_WIDTH))
        level = Text("▰" * filled, style=color)
        level.append("▱" * (TALK_LEVEL_WIDTH - filled), style=SUBTLE)
        if talk.mic:
            level.append(f"   {talk.mic}", style=MUTED)
        beside = [Text(label, style=f"bold {color}"), level, Text()]
        view = Text()
        active = (state not in ("paused", "guarding", "pushing", "waiting")
                  or speech.speaking())
        for ray, text in zip(reactor(self.spinner_frame, color, active),
                             beside):
            view.append_text(ray)
            view.append("   ")
            view.append_text(text)
            view.append("\n")
        view.append("\n")
        if self.talk_text:
            view.append(self.talk_text, style=TEXT)
        elif talk.ptt:
            view.append("tiens espace (ou appuie une fois) et parle, "
                        "lâche (ou rappuie) pour envoyer", style=MUTED)
        else:
            view.append("parle, friday répond quand tu te tais",
                        style=MUTED)
        view.append("\n\n")
        keys = [("ctrl+t", "quitter l'écoute"), ("ctrl+p", "commands")]
        if talk.ptt:
            keys.insert(0, ("espace", "envoyer" if talk.held else "parler"))
        view.append_text(keys_hint(*keys))
        return view

    def set_talk(self, on: bool) -> None:
        """Start or stop listening to the microphone (/talk)."""
        if on and self.talk is None:
            self.talk_text = ""
            self.talk = listen.Listener(
                lambda text, finished: self.call_from_thread(
                    self.heard, text, finished),
                on_barge=lambda text: self.call_from_thread(
                    self.barge_in, text),
                echo_text=speech.voiced_text)
            self.talk.ptt = self.talk_ptt
            self.talk.start()
            if self.session.voice:
                speech.speak(f"{greeting()} {TALK_GREETING}")
        elif not on and self.talk is not None:
            self.talk.stop()
            self.talk = None
        self.refresh_overlay()

    def set_ptt(self, on: bool) -> None:
        """Push-to-talk on or off (/ptt); on starts /talk."""
        self.talk_ptt = on
        self.ptt_holding = self.ptt_pending = False
        if self.talk is not None:
            self.talk.ptt, self.talk.held = on, False
        elif on:
            self.set_talk(True)
        self.refresh_overlay()

    def check_action(self, action: str,
                     parameters: tuple[object, ...]) -> bool | None:
        """Space is push-to-talk only in /talk with /ptt on and no dialog
        open, otherwise a space typed."""
        if action == "push_talk":
            return (self.talk is not None and self.talk.ptt
                    and len(self.screen_stack) == 1)
        return True

    def action_push_talk(self) -> None:
        """Space in push-to-talk: the first opens the microphone (and cuts
        friday off); held, its repeats keep it open; let go, or a second
        tap, sends what was said (check_ptt_release)."""
        talk = self.talk
        if talk is None:
            return
        self.ptt_last = time.monotonic()
        if not talk.held:
            self.ptt_holding = self.ptt_pending = False
            talk.held = True
            if self.busy or speech.speaking():
                talk.barged = talk.over_echo = True
                self.cut_off()
        elif self.ptt_pending:
            self.ptt_pending, self.ptt_holding = False, True
        elif not self.ptt_holding:
            self.ptt_pending = True
        self.refresh_overlay()

    def check_ptt_release(self, talk: listen.Listener) -> None:
        """Let go: no space for PTT_REPEAT_SECONDS after a held one, or
        after a second tap."""
        if not (talk.held and (self.ptt_holding or self.ptt_pending)):
            return
        if time.monotonic() - self.ptt_last >= PTT_REPEAT_SECONDS:
            talk.held = False
            self.ptt_holding = self.ptt_pending = False

    def heard(self, text: str, finished: bool) -> None:
        """The message said so far in /talk, transcribed again after each
        pause; sent once the speaker is silent (finished), or ends it with
        "point" (taken off). Said over friday, it waits for the end of
        the turn it cut off; only asking her to be quiet, it is not sent.
        """
        talk = self.talk
        if talk is None or (self.busy and not talk.barged):
            return
        message, send = listen.split_send(text)
        self.talk_text = message if send else text
        if send or finished:
            message = message if send else text
            self.talk_text = ""
            talk.clear()
            over, self.barge_message = self.barge_message, False
            if over and listen.HUSH.fullmatch(message):
                self.notify("friday se tait")
            elif self.busy:
                if message and not listen.FILLER.fullmatch(message):
                    self.pending_message = message
            elif listen.FAREWELL.fullmatch(message):
                self.set_talk(False)
                if self.session.voice:
                    speech.speak(farewell())
                self.notify(f"écoute : off. {farewell()}")
            elif message and not listen.FILLER.fullmatch(message):
                self.start_turn(message, spoken=True)

    def barge_in(self, text: str) -> None:
        """In /talk, the user spoke over friday: she stops, and what they
        say is the next message."""
        if self.talk is None:
            return
        self.barge_message = True
        self.talk_text = text
        self.cut_off()
        self.refresh_overlay()

    def cut_off(self) -> None:
        """Stop friday: the turn running and the answer being read. Of a
        spoken answer, the history keeps only what was heard, marked as
        cut off (ChatSession.mark_interrupted)."""
        said = self.heard_answer()
        if self.busy and self.turn_thread is not None:
            self.cutting = self.turn_spoken
            self.cut_said = said
            speech.stop()
            interrupt_thread(self.turn_thread)
            return
        reading = self.reveal["answer"] is not None and speech.speaking()
        speech.stop()
        if not reading:
            return
        self.session.mark_interrupted(said)
        if said is not None:
            self.reveal["answer"] = said or None
        self.end_reveal()
        self.system(Text(CUT_SHOWN, style=MUTED))

    def heard_answer(self) -> str | None:
        """What the user heard of the spoken answer, up to the word being
        said; None when the turn's answer is not spoken (it is read on
        screen)."""
        if not (self.turn_spoken and self.session.voice
                and speech.tts_command()):
            return None
        text = self.voice.text
        done, to, since, seconds = self.read_marks
        share = min((time.monotonic() - since) / max(seconds, 0.01), 1.0)
        cut = done + int((to - done) * share)
        if cut >= to:
            return text[:to].rstrip()
        space = text.rfind(" ", done, cut)
        cut = max(done, space)
        return f"{text[:cut].rstrip()} …" if cut else ""

    def start_pending(self) -> None:
        """Send the message said over friday, once her turn ended."""
        message, self.pending_message = self.pending_message, None
        if message and self.talk is not None and not self.busy:
            self.start_turn(message, spoken=True)

    # -- input ------------------------------------------------------------

    def on_prompt_input_submitted(self, event: PromptInput.Submitted) -> None:
        text = event.text
        for area in self.query(PromptArea):
            area.input.load_text("")
            area.input.history_index = None
            area.hide_completion()
        if not self.prompt_history or self.prompt_history[-1] != text:
            self.prompt_history.append(text)
        if text.startswith("/"):
            self.action_command(text)
            return
        if self.busy:
            self.notify("friday travaille encore (esc pour interrompre)",
                        severity="warning")
            return
        self.start_turn(text)

    def action_command(self, line: str) -> None:
        name, _, arg = line.strip().partition(" ")
        name = ALIASES.get(name, name)
        arg = arg.strip()
        if name == "/exit":
            self.exit()
            return
        if name == "/talk":
            on = self.talk is None if arg not in ("on", "off") else arg == "on"
            self.set_talk(on)
            self.notify(("écoute : on, espace pour parler" if self.talk_ptt
                         else "écoute : on, friday répond quand tu te tais")
                        if on else "écoute : off")
            return
        if name == "/ptt":
            on = (not self.talk_ptt if arg not in ("on", "off")
                  else arg == "on")
            self.set_ptt(on)
            self.notify("push-to-talk : on, tiens espace pour parler" if on
                        else "push-to-talk : off, friday répond quand tu "
                             "te tais")
            return
        if self.busy:
            self.notify("attends la fin du tour (esc pour interrompre)",
                        severity="warning")
            return
        session = self.session
        if name == "/help":
            self.action_palette()
        elif name in ("/agent", "/chat"):
            session.use_tools = name == "/agent"
            self.refresh_status()
        elif name == "/intense":
            from .__main__ import intense_info

            session.set_intense(not session.intense
                                if arg not in ("on", "off") else arg == "on")
            self.notify(intense_info(session))
            self.refresh_status()
        elif name == "/adaptive":
            from .__main__ import adaptive_info

            session.set_adaptive(not session.adaptive
                                 if arg not in ("on", "off") else arg == "on")
            self.notify(adaptive_info(session))
            self.refresh_status()
        elif name == "/check":
            if arg in ("on", "off"):
                session.check_work = arg == "on"
            self.notify(f"verification : "
                        f"{'on' if session.check_work else 'off'}")
        elif name == "/rewrite":
            if arg in ("on", "off"):
                session.rewrite = arg == "on"
            self.notify(f"reformulation : "
                        f"{'on' if session.rewrite else 'off'}")
        elif name == "/confirm":
            if arg in ("on", "off"):
                session.confirm_steps = arg == "on"
            self.notify(f"confirmation : "
                        f"{'on' if session.confirm_steps else 'off'}")
            self.refresh_status()
        elif name == "/commands":
            if arg in ("on", "off"):
                session.confirm_commands = arg == "on"
            self.notify(f"accord pour les commandes : "
                        f"{'on' if session.confirm_commands else 'off'}")
        elif name == "/allow":
            if arg:
                added = session.allowlist.add(arg)
                self.notify(f"{arg} : "
                            f"{'autorisee' if added else 'deja autorisee'}")
            else:
                self.system(Text("\n".join(session.allowlist.prefixes)
                                 or "(liste vide)", style=MUTED))
        elif name == "/disallow":
            removed = session.allowlist.remove(arg)
            self.notify(f"{arg} : "
                        f"{'retiree' if removed else 'pas dans la liste'}")
        elif name == "/diagnostics":
            if arg in ("on", "off"):
                session.diagnostics = arg == "on"
            self.notify(f"diagnostics : "
                        f"{'on' if session.diagnostics else 'off'}")
        elif name == "/voice":
            if arg in speech.ENGINES:
                speech.set_engine(arg)
            session.voice = (not session.voice
                             if arg not in ("on", "off", *speech.ENGINES)
                             else arg != "off")
            if session.voice:
                speech.warm_up()
            else:
                speech.stop()
            engine = speech.tts_command()
            self.notify(f"voix : {'on' if session.voice else 'off'}"
                        f" ({engine})" if engine else
                        "voix : aucune synthese vocale (say, espeak)")
        elif name == "/tts":
            if arg:
                self.action_command(f"/voice {arg}")
            else:
                self.pick_engine()
        elif name == "/diff":
            self.show_diff(arg or None)
        elif name == "/watch":
            on = self.watch_stop is None if arg not in ("on", "off") \
                else arg == "on"
            self.set_watch(on)
        elif name == "/undo":
            self.undo()
        elif name == "/models":
            if arg:
                self.set_model(arg)
            else:
                self.pick_model()
        elif name == "/model_name":
            model = session.conf.model_name
            text = Text(model, style=TEXT)
            text.append(f"  {provider_name(model) or ''}", style=MUTED)
            self.system(text)
        elif name == "/keys":
            text = Text()
            for provider in PROVIDERS:
                index, total = session.rotator.position(provider.api_key_env)
                text.append(f"{provider.name:10}", style=TEXT)
                text.append(f"cle {index}/{total}\n" if total
                            else "aucune cle\n", style=MUTED)
            text.rstrip()
            self.system(text)
        elif name == "/latence":
            self.system(Text(latency.report(), style=MUTED))
        elif name == "/bench":
            self.system(Text(session.bench(), style=MUTED))
        elif name == "/tokens":
            self.system(Text(
                f"session {session.session_in:,} "
                f"in / {session.session_out:,} out  historique "
                f"~{session.history_tokens():,} tokens  cache "
                f"{getattr(session, 'cached_in', 0):,}  dernier contexte "
                f"{getattr(session, 'last_context', 0):,}", style=MUTED))
        elif name == "/history":
            self.show_history(arg)
        elif name == "/resume":
            self.resume(arg)
        elif name == "/new":
            session.clear()
            session.session_in = session.session_out = 0
            session.cached_in = session.last_context = 0
            self.close_session()
            self.refresh_status()
        else:
            self.notify(f"commande inconnue : {name}", severity="error")

    def set_model(self, model: str) -> None:
        if model not in AUTHORIZED_LLM:
            self.notify(f"modele inconnu : {model}", severity="error")
            return
        session = self.session
        session.switch_model(model)
        session.preferred_model = model
        session.rotator.reset_key(session.conf.llm.api_key_env)
        self.refresh_status()

    def pick_engine(self) -> None:
        """Choose the voice engine in a dialog, the current one marked."""
        on = self.session.voice
        current = os.environ.get(speech.ENGINE_ENV, speech.DEFAULT_ENGINE)
        clips = len(speech.clone_clips())
        engines = {
            "kokoro": "Kokoro  voix féminine (siwis), rapide",
            "pocket": "Pocket TTS  voix féminine (estelle), à comparer",
            "supertonic": "Supertonic  voix F1, à comparer (projet archivé)",
            "piper": "Piper   voix masculine (Pierre), très rapide",
            "xtts": ("XTTS    voix clonée "
                     f"({clips} fichier{'s' if clips > 1 else ''}), lente"
                     if clips else "XTTS    Ana Florence, lente"),
        }
        items: list[tuple[str | None, Text]] = [
            (None, Text("Moteur de voix", style=f"bold {ACCENT}"))]
        for engine, description in engines.items():
            label = Text("● " if on and engine == current else "  ",
                         style=PRIMARY)
            label.append(description)
            items.append((engine, label))
        label = Text("  " if on else "● ", style=PRIMARY)
        label.append("Voix off")
        items.append(("off", label))

        def chosen(engine: str | None) -> None:
            if engine:
                self.action_command(f"/voice {engine}")
                self.refresh_status()

        self.push_screen(SelectDialog("Select voice", items), chosen)

    def pick_model(self) -> None:
        items: list[tuple[str | None, Text]] = []
        current = self.session.conf.model_name
        for provider in PROVIDERS:
            models = [m for m in AUTHORIZED_LLM if m in provider.models]
            if not models:
                continue
            items.append((None, Text(provider.name.capitalize(),
                                     style=f"bold {ACCENT}")))
            for model in models:
                label = Text("● " if model == current else "  ",
                             style=PRIMARY)
                label.append(model)
                items.append((model, label))

        def chosen(model: str | None) -> None:
            if model:
                self.set_model(model)

        self.push_screen(SelectDialog("Select model", items), chosen)

    def action_palette(self) -> None:
        width = max(len(name) for name, _ in COMMANDS) + 3
        items: list[tuple[str | None, Text]] = [
            (None, Text("Session", style=f"bold {ACCENT}"))]
        for name, help_ in COMMANDS:
            label = Text((help_[0].upper() + help_[1:]).ljust(44))
            label.append(name.ljust(width), style=MUTED)
            items.append((name, label))

        def chosen(name: str | None) -> None:
            if name:
                self.action_command(name)

        self.push_screen(SelectDialog("Commands", items), chosen)

    def action_switch_agent(self) -> None:
        if self.busy:
            self.notify("attends la fin du tour pour changer d'agent",
                        severity="warning")
            return
        self.session.use_tools = not self.session.use_tools
        self.refresh_status()

    def action_ctrl_c(self) -> None:
        focused = self.focused
        if isinstance(focused, PromptInput) and focused.text:
            focused.load_text("")
            return
        if self.busy:
            self.action_interrupt()
            return
        self.exit()

    def action_interrupt(self) -> None:
        reading = self.reveal["answer"] is not None and speech.speaking()
        if not reading and (not self.busy or self.turn_thread is None):
            return
        now = time.monotonic()
        if now - self.escape_at < INTERRUPT_WINDOW_SECONDS:
            self.cut_off()
            self.escape_at = 0.0
        else:
            self.escape_at = now

    def action_scroll(self, step: int) -> None:
        if step < 0:
            self.messages.scroll_page_up()
        else:
            self.messages.scroll_page_down()

    # -- history ----------------------------------------------------------

    def show_history(self, query: str) -> None:
        found = journal.conversations(query)[:HISTORY_SHOWN]
        self.listed = [path for path, _ in found]
        if not found:
            self.system(Text("aucune conversation" + (
                f" contenant « {query} »" if query else ""), style=MUTED))
            return
        text = Text()
        for number, (_, data) in enumerate(found, 1):
            text.append(f"{number:2}  ", style=f"bold {PRIMARY}")
            text.append(journal.summary(data) + "\n", style=TEXT)
        text.append("/resume <n> pour en reprendre une", style=MUTED)
        self.system(text)

    def resume(self, arg: str) -> None:
        listed = self.listed or [path for path, _ in
                                 journal.conversations()[:HISTORY_SHOWN]]
        if not arg.isdigit() or not 1 <= int(arg) <= len(listed):
            self.notify("/resume <n> : n d'une conversation de /history",
                        severity="warning")
            return
        session = self.session
        if session.journal is None:
            return
        turns = session.journal.resume(listed[int(arg) - 1])
        session.restore(turns)
        self.close_session()
        for turn in turns:
            self.set_title(turn["question"])
            self.add(user_line(turn["question"]),
                     Markdown(turn["answer"], classes="assistant"))
        self.system(Text(f"conversation reprise ({len(turns)} echanges), "
                         "la suite s'y ajoute", style=MUTED))
        self.refresh_status()

    # -- agent turn -------------------------------------------------------

    def start_turn(self, text: str, spoken: bool = False) -> None:
        speech.stop()
        self.end_reveal()
        self.turn_spoken = spoken
        self.voice.on_progress = self.progress if spoken else None
        self.read_marks = (0, 0, 0.0, 0.0)
        self.cutting, self.cut_said = False, None
        talk = self.talk
        latency.begin(spoken, talk.ended_at if spoken and talk else None)
        latency.mark("sent")
        self.open_session()
        self.set_title(text)
        self.turn_agent = AGENTS[self.session.use_tools]
        self.add(user_line(text, self.turn_agent[1]))
        self.busy = True
        self.turn_started = started = time.monotonic()
        self.word_offset = random.randrange(len(THINKING_WORDS))
        self.refresh_status()
        self.ack_command = None
        self.ack_due = False
        if spoken and self.session.voice:
            self.prepare_ack(text, started)
            self.set_timer(ACK_DELAY_SECONDS,
                           lambda: self.acknowledge(started))
        self.run_turn(text)

    @work(thread=True, group="ack")
    def prepare_ack(self, text: str, started: float) -> None:
        """Have the acknowledgment of `text` written and synthesized, as
        the turn begun at `started` sends its first request."""
        session = self.session
        model = ack_model(session.available_models())
        if model is None:
            return
        phrase, tokens_in, tokens_out = write_ack(
            model, text, session.history[-2:], self.recent_acks)
        session.session_in += tokens_in
        session.session_out += tokens_out
        command = speech.prepare_ack(phrase) if phrase else None
        if phrase:
            self.recent_acks = [*self.recent_acks, phrase][-RECENT_ACKS:]
        if command is not None:
            self.call_from_thread(self.ack_ready, command, started)

    def ack_ready(self, command: list[str], started: float) -> None:
        """The acknowledgment of the turn begun at `started` can be said:
        at once when its time has come, else when it does."""
        if self.turn_started != started:
            return
        self.ack_command = command
        if self.ack_due:
            self.acknowledge(started)

    def acknowledge(self, started: float) -> None:
        """Say that the message was heard, when the turn begun at
        `started` is still running, nothing is said yet and it is not too
        late; when its phrase is not ready, it is said once it is."""
        if not (self.busy and self.turn_started == started
                and not speech.speaking()):
            return
        if time.monotonic() - started > ACK_LATEST_SECONDS:
            return
        if self.ack_command is None:
            self.ack_due = True
            return
        command, self.ack_command = self.ack_command, None
        self.ack_due = False
        speech.acknowledge(command)

    @work(thread=True, exclusive=True, group="turn")
    def run_turn(self, text: str) -> None:
        self.turn_thread = threading.get_ident()
        try:
            answer = self.session.turn(text, spoken=self.turn_spoken)
        except BaseException as error:  # noqa: BLE001
            answer = ("[turn interrupted]"
                      if isinstance(error, KeyboardInterrupt)
                      else f"[turn stopped: {error}]")
        finally:
            self.turn_thread = None
        self.call_from_thread(self.finish_turn, answer)

    def finish_turn(self, answer: str) -> None:
        latency.mark("done")
        self.busy = False
        self.watch_turn_done = True
        elapsed = time.monotonic() - self.turn_started
        failed = answer.startswith(ERROR_PREFIXES)
        name, color = self.turn_agent
        meta = Text()
        meta.append("◈ ", style=color)
        meta.append(name, style=TEXT)
        meta.append(f" · {elapsed:.1f}s", style=MUTED)
        if self.cutting:
            self.finish_cut_turn(answer, meta)
            return
        revealing = (self.turn_spoken and not failed
                     and self.session.voice and speech.tts_command())
        if failed:
            self.error(hide_models(answer.strip("[]")))
        elif revealing:
            self.reveal["answer"], self.reveal["meta"] = answer, meta
        else:
            self.add(Markdown(answer, classes="assistant"))
        self.voice.done(answer, failed)
        if not revealing:
            self.add(Static(meta, classes="meta"))
        self.refresh_status()
        self.start_pending()

    def finish_cut_turn(self, answer: str, meta: Text) -> None:
        """End of a spoken turn cut off by the user: what they heard of
        its answer stays, on screen and in the history."""
        said, failed = self.cut_said, answer.startswith(ERROR_PREFIXES)
        self.cutting, self.cut_said = False, None
        self.session.mark_interrupted(said)
        self.end_reveal()
        shown = said if said is not None else ("" if failed else answer)
        if shown:
            self.add(Markdown(shown, classes="assistant"))
        self.system(Text(CUT_SHOWN, style=MUTED))
        self.voice.done(answer, True)
        self.add(Static(meta, classes="meta"))
        self.refresh_status()
        self.start_pending()

    # -- spoken answer, written as it is read -----------------------------

    def progress(self, read_to: int, seconds: float) -> None:
        """From the speech thread: the answer is read up to `read_to` in
        `seconds`; read_marks keep where the voice is, for cut_off."""
        self.read_marks = (self.read_marks[1], read_to, time.monotonic(),
                           seconds)
        self.call_from_thread(self.reveal_to, read_to, seconds)

    def reveal_to(self, read_to: int, seconds: float) -> None:
        reveal = self.reveal
        if reveal["widget"] is None:
            widget = Static(classes="assistant spoken")
            reveal["widget"] = widget
            self.add(widget)
        reveal["from"] = reveal["shown"]
        reveal["to"], reveal["since"] = read_to, time.monotonic()
        reveal["seconds"] = max(seconds * REVEAL_PACE, REVEAL_MIN_SECONDS)

    def tick_reveal(self) -> None:
        """Write the spoken answer word by word, as far as the voice is;
        once it is done, show the answer in full, formatted."""
        reveal = self.reveal
        if reveal["answer"] is not None and not speech.speaking():
            self.end_reveal()
            return
        widget = reveal["widget"]
        if widget is None:
            return
        text = (self.voice.stream.raw if self.voice.stream is not None
                else reveal["answer"] or "")
        done = min((time.monotonic() - reveal["since"])
                   / reveal["seconds"], 1.0)
        target = round(reveal["from"]
                       + (reveal["to"] - reveal["from"]) * done)
        space = text.find(" ", target)
        shown = max(reveal["shown"], target if done == 1.0 or space < 0
                    else min(space, reveal["to"]))
        if shown != reveal["shown"]:
            reveal["shown"] = shown
            written = Text(text[:shown], style=TEXT)
            written.append(" ▍", style=PRIMARY)
            widget.update(written)
            self.messages.scroll_end(animate=False)

    def end_reveal(self) -> None:
        """The answer in full, formatted, in place of its spoken writing."""
        reveal = self.reveal
        answer, meta = reveal["answer"], reveal["meta"]
        if reveal["widget"] is not None:
            reveal["widget"].remove()
        if answer is not None:
            self.add(Markdown(answer, classes="assistant"))
        if meta is not None:
            self.add(Static(meta, classes="meta"))
        self.reveal = new_reveal()

    def approve_step(self, code: str) -> str | None:
        """Called from the turn thread: wait for the user's decision.

        Polls the event so Esc Esc can still interrupt the turn; the dialog
        is then closed as a refusal.
        """
        done = threading.Event()
        reply: list[str | None] = [""]
        dialog = ApproveDialog(code)

        def chosen(value: str | None) -> None:
            reply[0] = value
            done.set()

        self.call_from_thread(self.push_screen, dialog, chosen)
        try:
            while not done.wait(0.1):
                pass
        except KeyboardInterrupt:
            if not done.is_set():
                self.call_from_thread(dialog.dismiss, "")
            raise
        return reply[0]

    def listener(self, kind: str, data: dict[str, Any]) -> None:
        if threading.get_ident() == self.main_thread:
            self.on_agent_event(kind, data)
        else:
            self.call_from_thread(self.on_agent_event, kind, data)

    def on_agent_event(self, kind: str, data: dict[str, Any]) -> None:
        if kind == "step":
            self.show_step(data["code"], data["observation"])
        elif kind == "check":
            text = Text()
            text.append("◇ ", style=INFO)
            text.append(f"Verification {data['check']}/{data['total']}",
                        style=TEXT)
            text.append(" : le resultat correspond-il a la demande ?",
                        style=MUTED)
            self.add(Static(text, classes="tool"))
        elif kind == "switch":
            self.refresh_status()
        elif kind == "error":
            self.error(hide_models(data["text"]))
        else:
            self.add(Static(Text(hide_models(data["text"]), style=MUTED),
                            classes="notice"))

    def show_step(self, code: str, observation: str) -> None:
        calls = tool_calls(code, self.session.tool_names)
        widgets: list[Widget] = []
        for call in calls:
            name, _, args = call.partition("(")
            line = Text()
            line.append(f"{tool_icon(name)} ", style=MUTED)
            line.append(name, style=TEXT)
            line.append(f" {args.rstrip(')')}", style=MUTED)
            widgets.append(Static(line, classes="tool"))
        failed = "Traceback" in observation or "Error" in observation
        raw = not calls and code.strip()
        shell = any(tool_icon(call.partition("(")[0]) == "$"
                    for call in calls)
        if raw or shell or failed:
            block = Text()
            if raw:
                block.append("$ ", style=MUTED)
                block.append(clip_lines(code, STEP_OUTPUT_LINES),
                             style=TEXT)
                block.append("\n\n")
            block.append(clip_lines(observation, STEP_OUTPUT_LINES),
                         style=ERROR if failed else MUTED)
            widgets.append(Static(block, classes="block"))
        elif widgets:
            widgets[-1].styles.margin = (0, 3, 1, 3)
        if widgets:
            self.add(*widgets)

    @work(thread=True, exclusive=True, group="diff")
    def undo(self) -> None:
        report = self.session.undo()
        self.call_from_thread(self.system, Text(report, style=MUTED))

    @work(thread=True, exclusive=True, group="diff")
    def show_diff(self, path: str | None) -> None:
        result = self.session.conf.sandbox.execute(
            f"print(session_diff(filepath={path!r}))")
        if result.error:
            self.call_from_thread(self.error, result.error)
            return
        diff = (result.stdout or "").strip() or "aucune modification"
        self.call_from_thread(self.system, Syntax(
            diff, "diff", theme="monokai", background_color=PANEL,
            word_wrap=True))

    # -- mentor panel -----------------------------------------------------

    @property
    def watch_panel(self) -> WatchPanel:
        return self.query_one("#watch", WatchPanel)

    def action_toggle_watch(self) -> None:
        self.set_watch(self.watch_stop is None)

    def set_watch(self, on: bool) -> None:
        """Open the Mentor panel and start watching, or stop both."""
        if on == (self.watch_stop is not None):
            return
        if on:
            self.watch_stop = threading.Event()
            self.watch_turn_done = False
            self.watch_panel.display = True
            self.watch_loop(self.watch_stop)
        else:
            assert self.watch_stop is not None
            self.watch_stop.set()
            self.watch_stop = None
            self.watch_panel.display = False
        self.notify(f"mentor : {'on' if on else 'off'}")

    def add_watch_tokens(self, tokens_in: int, tokens_out: int) -> None:
        self.session.session_in += tokens_in
        self.session.session_out += tokens_out
        self.refresh_status()

    @work(thread=True, group="watch", exit_on_error=False)
    def watch_loop(self, stop: threading.Event) -> None:
        """Run the mentor; an unexpected error stops it, never friday."""
        try:
            self.mentor(stop)
        except Exception as error:  # noqa: BLE001
            self.call_from_thread(
                self.watch_panel.set_status,
                hide_models(f"arrete : {type(error).__name__}: {error}"),
                ERROR)

    def mentor(self, stop: threading.Event) -> None:
        """Poll the project; review a change once it has settled.

        A change is reviewed when nothing moved for WATCH_QUIET_SECONDS,
        at most once every WATCH_COOLDOWN_SECONDS. A change seen while the
        agent runs a turn is the agent's: the mentor explains it, then sums
        up the whole turn as soon as it ends.
        """
        panel = self.watch_panel
        status = self.call_from_thread
        status(panel.set_status, "indexe le projet")
        watcher = RepoWatcher(self.session.root)
        status(panel.set_status, "observe les modifications")
        seen: dict[Path, tuple[int, int] | None] = {}
        settled_at = time.monotonic()
        next_review = retry_at = 0.0
        backlog = ""
        by_agent = False
        turn_files: set[str] = set()
        while not stop.wait(WATCH_POLL_SECONDS):
            changed = watcher.changed()
            current = {path: watcher.stamp(path) for path in changed}
            now = time.monotonic()
            if current != seen:
                seen = current
                settled_at = now
            files = sorted(str(path.relative_to(watcher.root))
                           for path in changed)
            if changed and self.busy:
                by_agent = True
            if by_agent:
                turn_files.update(files)
            final = self.watch_turn_done and not self.busy
            if final and not turn_files:
                self.watch_turn_done = False
                final = False
            if now < retry_at:
                continue
            if not final and (not changed
                              or now - settled_at < WATCH_QUIET_SECONDS
                              or now < next_review):
                continue
            diff = "\n".join(part for part in (backlog, watcher.diff(changed))
                             if part)
            seen = {}
            if not diff.strip() and not final:
                continue
            if final:
                files = sorted(turn_files)
            status(panel.set_status,
                   "bilan du tour de l'agent…" if final
                   else "relit les modifications de l'agent…" if by_agent
                   else "relit tes modifications…", INFO)
            reply = self.watch_review(watcher.root, diff, files, by_agent,
                                      final)
            if isinstance(reply, str):
                backlog = diff
                retry_at = time.monotonic() + WATCH_RETRY_SECONDS
                status(panel.set_status,
                       f"en pause ({int(WATCH_RETRY_SECONDS)}s)", WARNING)
                status(panel.add_note, files, reply, True)
                continue
            text, tokens_in, tokens_out = reply
            if stop.is_set():
                break
            author = ("agent · fin du tour" if final
                      else "agent" if by_agent else "toi")
            backlog = ""
            next_review = time.monotonic() + WATCH_COOLDOWN_SECONDS
            if final:
                self.watch_turn_done = False
                turn_files = set()
            by_agent = self.busy
            self.watch_notes = (self.watch_notes + [text])[-WATCH_NOTES:]
            status(self.add_watch_tokens, tokens_in, tokens_out)
            status(panel.add_note, files, text or "(rien a signaler)", False,
                   author)
            status(panel.set_status, "observe les modifications")

    def watch_models(self) -> list[str]:
        """Models the mentor tries, in order: those of the "mentor" role
        of models.json (Claude Opus), then the agent's current one, then
        every other model with a key, minus those that failed lately for
        the mentor or for the agent."""
        session = self.session
        now = time.monotonic()
        agent_down = getattr(session, "down", {})
        current = session.conf.model_name
        mentors = [model for model in ROLES.get("mentor", ())
                   if has_key(spec_for_model(model))]
        models = mentors + [current] + [
            model for model in AUTHORIZED_LLM
            if model != current and model not in agent_down
            and has_key(spec_for_model(model))]
        models = list(dict.fromkeys(models))
        return [model for model in models
                if self.watch_down.get(model, 0.0) <= now][:WATCH_MAX_MODELS]

    def watch_review(self, root: Path, diff: str, files: list[str],
                     by_agent: bool,
                     final: bool) -> tuple[str, int, int] | str:
        """The mentor's remarks, falling back through the models like the
        agent does; the reason as a string when none of them answered.

        Any error is caught: a provider answering something unexpected
        must not end the mentor's thread.
        """
        session = self.session
        reason = "aucun modele disponible pour le moment"
        for model in self.watch_models():
            url = (session.conf.api_url if model == session.conf.model_name
                   else None)
            try:
                return review(make_llm(model, url), root, diff,
                              self.watch_notes, files, by_agent=by_agent,
                              final=final)
            except Exception as error:  # noqa: BLE001
                self.watch_down[model] = (time.monotonic()
                                          + WATCH_RETRY_SECONDS)
                code = (error.response.status_code
                        if isinstance(error, httpx.HTTPStatusError) else None)
                reason = ("quota des modeles atteint" if code == 429
                          else hide_models(f"{type(error).__name__}: {error}"))
        return reason


def run_tui(session: ChatSession) -> None:
    try:
        FridayApp(session).run()
    finally:
        # A Ctrl+C during shutdown skips on_unmount: errors raised after
        # must go to the terminal, not to a TUI with no widget left.
        set_listener(None)
