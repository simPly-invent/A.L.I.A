"""friday: interactive coding chat on a project directory.

The model reaches the project through the workspace MCP server, from the
sandbox; API keys are read from the environment, never from the command
line.
"""
from __future__ import annotations

import argparse
import os
import shlex
import sys
import time
from pathlib import Path

from agent import (
    Sandbox,
    SandboxConfig,
    chat_completions_url,
    check_api_key,
    is_http_url,
    run_cli,
)
from llm import PROVIDERS, default_model, make_llm
from schemas import AgentLoopConf
from schemas.models_config import AUTHORIZED_LLM
from schemas.tools.limits import (
    CHAT_LIMITS,
    CHAT_SANDBOX_TIMEOUT_SECONDS,
    NETWORK_IMPORTS,
    WORKSPACE_MCP_SERVER,
)
from src import journal, latency, speech
from src.chat_session import ChatSession
from src.display_func import (
    farewell,
    greeting,
    show_answer,
    show_diff,
    show_error,
    show_turn_stats,
)
from src.voice_rewrite import rewriter

try:
    import readline  # noqa: F401  (line editing and history in input())
except ImportError:
    pass

FORK_SAFETY_ENV = "OBJC_DISABLE_INITIALIZE_FORK_SAFETY"
VOICE_BAR_WIDTH = 30
HISTORY_SHOWN = 15
HELP = """\
/agent         mode agent: le modele lit et modifie les fichiers (defaut)
/chat          mode chat: conversation sans outils (moins de tokens)
/intense [on|off] gros projets : plan suivi, aucune limite, auto (sans accord)
/adaptive [on|off] Claude selon la tache : haiku simple, sonnet moyen, opus complexe
/check [on|off] verifie le resultat contre la demande avant de finir
/rewrite [on|off] reformule chaque message court avant de l'envoyer
/confirm [on|off] demande ton accord avant chaque etape de l'agent
/commands [on|off] demande ton accord avant chaque commande systeme
/allow [commande] liste ou ajoute une commande toujours autorisee
/disallow commande retire une commande de la liste
/diagnostics [on|off] erreurs du compilateur/linter apres chaque edition
/voice [on|off] bascule la voix : lit les reponses, sauf le code
/diff [chemin] ce que friday a modifie depuis le lancement
/undo          annule les modifications de fichiers du dernier tour
/history [mot] conversations passees, ou celles contenant un mot
/resume n      reprend la conversation n de /history
/model [nom]   affiche ou change le modele
/models        liste les modeles autorises
/keys          position de la rotation des cles API par provider
/tokens        tokens consommes et taille de l'historique
/bench         rate limits par modele et modeles encore valides
/latence       temps de reponse des derniers tours, etape par etape
/clear         oublie la conversation
/exit          quitte (ou Ctrl+D)
Une ligne finissant par \\ continue sur la ligne suivante."""


def parse_chat_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="friday")
    parser.add_argument("--root", type=Path, default=Path.cwd(),
                        help="project directory (default: current one)")
    parser.add_argument("--model-name", default=None)
    parser.add_argument("--provider-url", default=None)
    parser.add_argument("--allow-shell", action="store_true",
                        help="run system commands without asking")
    parser.add_argument("--no-tools", action="store_true",
                        help="start in chat mode")
    parser.add_argument("--restricted", action="store_true",
                        help="restricted sandbox: import, builtin and file "
                             "allowlists, no subprocess")
    parser.add_argument("--no-network", action="store_true",
                        help="cut the sandbox from the internet and drop "
                             "the web tools")
    parser.add_argument("--no-rewrite", action="store_true",
                        help="send each message as written, without "
                             "rewriting it first")
    parser.add_argument("--intense", action="store_true",
                        help="start in intense mode, for big projects")
    parser.add_argument("--adaptive", action="store_true",
                        help="Claude by task: haiku for simple requests, "
                             "sonnet for normal ones, opus for complex ones")
    parser.add_argument("--confirm", action="store_true",
                        help="ask before running each step of the agent")
    parser.add_argument("--no-voice", action="store_true",
                        help="do not read the final answers aloud")
    parser.add_argument("--tts", choices=speech.ENGINES, default=None,
                        help="voice engine: piper (fast, light), kokoro "
                             "(light and natural, about 330 MB), xtts "
                             "(the most natural, about 2 GB, slow), pocket "
                             "or supertonic (to compare with kokoro); "
                             "default: kokoro, piper where it is not "
                             "installed")
    parser.add_argument("--plain", action="store_true",
                        help="line-based interface instead of the "
                             "full-screen one")
    parser.add_argument("--stdio", action="store_true",
                        help="JSON lines on stdin/stdout, for an editor "
                             "extension (implies --no-voice)")
    args = parser.parse_args()
    if args.tts is not None:
        speech.set_engine(args.tts)
    if not args.root.is_dir():
        parser.error(f"--root: not a directory: {args.root}")
    if args.model_name is not None and args.model_name not in AUTHORIZED_LLM:
        parser.error(f"--model-name: unknown model {args.model_name!r}, "
                     f"choose from: {', '.join(AUTHORIZED_LLM)}")
    if args.provider_url is not None:
        if not is_http_url(args.provider_url):
            parser.error(f"--provider-url: not an http(s) URL: "
                         f"{args.provider_url!r}")
        args.provider_url = chat_completions_url(args.provider_url)
    args.root = args.root.resolve()
    return args


def workspace_command(root: Path, allow_shell: bool,
                      allow_network: bool, restricted: bool = False) -> str:
    """Shell command starting the workspace MCP server on `root`.

    A restricted sandbox cannot start processes, so it does not get
    run_code either, unless the shell was explicitly allowed. run_command
    is always there: the user approves each command.
    """
    command = (f"{shlex.quote(sys.executable)} "
               f"{shlex.quote(str(WORKSPACE_MCP_SERVER))} "
               f"--root {shlex.quote(str(root))}")
    command += " --no-run-code" if restricted and not allow_shell else ""
    return command + ("" if allow_network else " --no-network")


def use_project_python(root: Path) -> None:
    """Put a Python with pytest first in PATH for the commands the agent
    runs: the project's .venv when it has one, then friday's own Python.
    Without it, `python` is missing and `pytest` is not installed."""
    bins = [root / name / "bin" for name in (".venv", "venv")
            if (root / name / "bin" / "python").exists()]
    bins.append(Path(sys.executable).parent)
    os.environ["PATH"] = os.pathsep.join(
        [str(path) for path in bins] + [os.environ.get("PATH", "")])


def sandbox_config(root: Path, allow_network: bool,
                   restricted: bool = False) -> SandboxConfig:
    """Sandbox rooted at the directory friday was started from."""
    config = SandboxConfig(
        max_execution_time_seconds=CHAT_SANDBOX_TIMEOUT_SECONDS,
        allowed_directories=[str(root)],
        working_directory=str(root),
        allow_network=allow_network,
        restricted=restricted,
    )
    if allow_network and restricted:
        config.authorized_imports += NETWORK_IMPORTS
    return config


def read_message(suggestion: str = "") -> str:
    """Read one message; a trailing backslash continues the line, and a
    lone ">" sends the suggestion."""
    if suggestion:
        print(f"\n  suggestion : {suggestion}  (> pour l'envoyer)")
    lines = [input("\n> ")]
    if suggestion and lines[0].strip() == ">":
        print(f"> {suggestion}")
        return suggestion
    while lines[-1].endswith("\\"):
        lines[-1] = lines[-1][:-1]
        lines.append(input("... "))
    return "\n".join(lines).strip()


def approve_step(code: str) -> str | None:
    """Ask before running `code`: None runs it, a string refuses it."""
    print("\n".join(f"  > {line}" for line in code.splitlines()))
    try:
        reply = input("executer ? [Entree = oui, t = toujours autoriser ces "
                      "commandes, n = non, ou une consigne] ")
    except EOFError:
        return ""
    reply = reply.strip()
    if reply.lower() in ("", "o", "oui", "y", "yes"):
        return None
    return "" if reply.lower() in ("n", "non", "no") else reply


def adaptive_info(session: ChatSession) -> str:
    """What /adaptive says after switching."""
    if not session.adaptive:
        return "mode adaptatif : off"
    return ("mode adaptatif : on (Claude selon la tache : haiku simple, "
            "sonnet moyen, opus complexe)")


def intense_info(session: ChatSession) -> str:
    """What /intense says after switching."""
    if not session.intense:
        return "mode intense : off (boucle normale)"
    info = ("mode intense : on (aucune limite d'etapes, plan suivi, "
            "verification poussee, beaucoup de tokens, auto : aucune "
            "demande d'accord)")
    return info if session.use_tools else info + " -- passe en /agent"


def run_command(session: ChatSession, line: str) -> bool:
    """Handle a /command; return False when the user wants to quit."""
    name, _, arg = line.partition(" ")
    arg = arg.strip()
    if name in ("/exit", "/quit"):
        return False
    if name == "/help":
        print(HELP)
    elif name in ("/agent", "/chat"):
        session.use_tools = name == "/agent"
        print(f"mode {name[1:]}")
    elif name == "/intense":
        session.set_intense(not session.intense if arg not in ("on", "off")
                            else arg == "on")
        print(intense_info(session))
    elif name == "/adaptive":
        session.set_adaptive(not session.adaptive
                             if arg not in ("on", "off") else arg == "on")
        print(adaptive_info(session))
    elif name == "/check":
        if arg in ("on", "off"):
            session.check_work = arg == "on"
        print(f"verification : {'on' if session.check_work else 'off'}")
    elif name == "/rewrite":
        if arg in ("on", "off"):
            session.rewrite = arg == "on"
        print(f"reformulation : {'on' if session.rewrite else 'off'}")
    elif name == "/confirm":
        if arg in ("on", "off"):
            session.confirm_steps = arg == "on"
        print(f"confirmation : {'on' if session.confirm_steps else 'off'}")
    elif name == "/commands":
        if arg in ("on", "off"):
            session.confirm_commands = arg == "on"
        print(f"accord pour les commandes : "
              f"{'on' if session.confirm_commands else 'off'}")
    elif name == "/allow":
        if arg:
            added = session.allowlist.add(arg)
            print(f"{arg} : {'autorisee' if added else 'deja autorisee'}")
        else:
            print("\n".join(session.allowlist.prefixes) or "(liste vide)")
    elif name == "/disallow":
        removed = session.allowlist.remove(arg)
        print(f"{arg} : {'retiree' if removed else 'pas dans la liste'}")
    elif name == "/diagnostics":
        if arg in ("on", "off"):
            session.diagnostics = arg == "on"
        print(f"diagnostics : {'on' if session.diagnostics else 'off'}")
    elif name == "/voice":
        if arg in speech.ENGINES:
            speech.set_engine(arg)
        session.voice = (not session.voice if arg not in ("on", "off",
                                                          *speech.ENGINES)
                         else arg != "off")
        if session.voice:
            speech.warm_up()
            wait_for_voice()
        else:
            speech.stop()
        engine = speech.tts_command()
        print(f"voix : {'on' if session.voice else 'off'} ({engine})"
              if engine else "voix : aucune synthese vocale (say, espeak)")
    elif name == "/history":
        found = journal.conversations(arg)[:HISTORY_SHOWN]
        for number, (_, data) in enumerate(found, 1):
            print(f"{number:2}  {journal.summary(data)}")
        if not found:
            print("aucune conversation")
    elif name == "/resume":
        found = journal.conversations()[:HISTORY_SHOWN]
        if (not arg.isdigit() or not 1 <= int(arg) <= len(found)
                or session.journal is None):
            show_error("/resume n : n d'une conversation de /history")
        else:
            turns = session.journal.resume(found[int(arg) - 1][0])
            session.restore(turns)
            for turn in turns:
                print(f"\n> {turn['question']}")
                show_answer(turn["answer"])
            print(f"conversation reprise ({len(turns)} echanges)")
    elif name in ("/talk", "/ptt"):
        print(f"{name} : seulement dans l'interface plein ecran (sans --plain)")
    elif name == "/diff":
        result = session.conf.sandbox.execute(
            f"print(session_diff(filepath={arg or None!r}))")
        if result.error:
            show_error(result.error)
        else:
            show_diff(result.stdout or "")
    elif name == "/undo":
        print(session.undo())
    elif name == "/model":
        if not arg:
            print(f"{session.conf.model_name} ({session.conf.api_url})")
        elif arg not in AUTHORIZED_LLM:
            show_error(f"modele inconnu : {arg!r} (voir /models)")
        else:
            session.switch_model(arg)
            session.preferred_model = arg
            session.rotator.reset_key(session.conf.llm.api_key_env)
            print(f"modele : {arg}")
    elif name == "/models":
        print("\n".join(AUTHORIZED_LLM))
    elif name == "/keys":
        for provider in PROVIDERS:
            index, total = session.rotator.position(provider.api_key_env)
            state = f"cle {index}/{total}" if total else "aucune cle"
            print(f"{provider.name:10} {state}")
    elif name in ("/latence", "/latency"):
        print(latency.report())
    elif name == "/bench":
        print(session.bench())
    elif name == "/tokens":
        show_turn_stats(session.session_in, session.session_out,
                        session.conf.model_name, session.history_tokens())
    elif name == "/clear":
        session.clear()
        print("conversation oubliee")
    else:
        show_error(f"commande inconnue : {name} (voir /help)")
    return True


def wait_for_voice() -> None:
    """Show the voice warm-up as a bar until it is ready; Ctrl+C stops
    waiting, the voice goes on loading."""
    shown = False
    try:
        while (progress := speech.warming()) is not None:
            fraction, step = progress
            filled = round(fraction * VOICE_BAR_WIDTH)
            print(f"\rvoix  [{'#' * filled}{'.' * (VOICE_BAR_WIDTH - filled)}]"
                  f" {int(fraction * 100):3d}%  {step}\033[K", end="",
                  flush=True)
            shown = True
            time.sleep(0.2)
    except KeyboardInterrupt:
        pass
    if shown:
        print("\r\033[K", end="", flush=True)


def repl(session: ChatSession) -> None:
    mode = "agent" if session.use_tools else "chat"
    print(greeting())
    print(f"friday sur {session.root} | {session.conf.model_name} | "
          f"mode {mode} | /help pour les commandes")
    wait_for_voice()
    voice = speech.AnswerVoice(
        lambda: session.voice,
        rewriter(session.available_models, lambda: session.conf.model_name))
    session.on_answer = voice.heard
    while True:
        try:
            line = read_message(session.suggestion)
        except (EOFError, KeyboardInterrupt):
            print(f"\n{farewell()}")
            return
        if not line:
            continue
        if line.startswith("/"):
            if not run_command(session, line):
                print(farewell())
                return
            continue
        speech.stop()
        latency.begin(spoken=False)
        answer = session.turn(line)
        latency.mark("done")
        show_answer(answer)
        voice.done(answer, answer.startswith(("[provider error", "[turn ")))
        show_turn_stats(session.session_in, session.session_out,
                        session.conf.model_name, session.history_tokens())


def move_old_data() -> None:
    """Move the data kept under a former name (alia, then jarvis before
    it) to friday's, once."""
    config = Path(os.environ.get("XDG_CONFIG_HOME", "~/.config")).expanduser()
    for base in (Path.home() / ".local" / "share", Path.home() / ".cache",
                 config):
        new = base / "friday"
        for old in (base / "alia", base / "jarvis"):
            if old.is_dir() and not new.exists():
                old.rename(new)


def main() -> None:
    move_old_data()
    args = parse_chat_args()
    check_api_key()
    use_project_python(args.root)
    sandbox = Sandbox(
        command_stdio=workspace_command(args.root, args.allow_shell,
                                        not args.no_network,
                                        args.restricted),
        config=sandbox_config(args.root, not args.no_network,
                              args.restricted),
    )
    try:
        conf = AgentLoopConf(
            llm=make_llm(args.model_name or default_model(),
                         args.provider_url),
            api_url_override=args.provider_url,
            sandbox=sandbox,
            max_iterations=CHAT_LIMITS["iterations"],
            max_input_tokens=CHAT_LIMITS["input"],
            max_output_tokens=CHAT_LIMITS["output"],
            max_wall_time_seconds=CHAT_LIMITS["wall_time"],
        )
        session = ChatSession(conf, args.root, use_tools=not args.no_tools)
        session.journal = journal.Journal(args.root)
        session.preferred_model = args.model_name
        session.set_intense(args.intense)
        if args.adaptive:
            session.set_adaptive(True)
        session.confirm_steps = args.confirm
        session.rewrite = not args.no_rewrite
        session.confirm_commands = not args.allow_shell
        session.voice = not (args.no_voice or args.stdio)
        if session.voice:
            speech.warm_up()
        if args.stdio:
            from .stdio import run_stdio
            run_stdio(session)
        elif args.plain or not (sys.stdin.isatty() and sys.stdout.isatty()):
            session.approve = approve_step
            repl(session)
        else:
            from .tui import run_tui
            run_tui(session)
    finally:
        speech.stop()
        sandbox.close()


def ensure_fork_safe() -> None:
    """Restart once on macOS with the Objective-C fork check disabled.

    The sandbox forks its workers; on macOS a forked child that touches a
    system framework (proxy lookup, DNS) aborts unless this variable is
    set when the process starts, so setting it later is not enough.
    """
    if (sys.platform == "darwin"
            and os.environ.get(FORK_SAFETY_ENV) != "YES"):
        os.environ[FORK_SAFETY_ENV] = "YES"
        os.execv(sys.executable,
                 [sys.executable, "-m", "agent_chat", *sys.argv[1:]])


def entry() -> None:
    ensure_fork_safe()
    run_cli(main)


if __name__ == "__main__":
    entry()
