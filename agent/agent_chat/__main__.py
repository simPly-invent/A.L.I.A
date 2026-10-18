"""freecode: interactive coding chat on a project directory.

The model reaches the project through the workspace MCP server, from the
sandbox; API keys are read from the environment, never from the command
line.
"""
from __future__ import annotations

import argparse
import shlex
import sys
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
from src.chat_session import ChatSession
from src.display_func import (
    show_answer,
    show_diff,
    show_error,
    show_turn_stats,
)

try:
    import readline  # noqa: F401  (line editing and history in input())
except ImportError:
    pass

HELP = """\
/agent         mode agent: le modele lit et modifie les fichiers (defaut)
/chat          mode chat: conversation sans outils (moins de tokens)
/check [on|off] verifie le resultat contre la demande avant de finir
/diff [chemin] ce que freecode a modifie depuis le lancement
/model [nom]   affiche ou change le modele
/models        liste les modeles autorises
/keys          position de la rotation des cles API par provider
/tokens        tokens consommes et taille de l'historique
/clear         oublie la conversation
/exit          quitte (ou Ctrl+D)
Une ligne finissant par \\ continue sur la ligne suivante."""


def parse_chat_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="freecode")
    parser.add_argument("--root", type=Path, default=Path.cwd(),
                        help="project directory (default: current one)")
    parser.add_argument("--model-name", default=None)
    parser.add_argument("--provider-url", default=None)
    parser.add_argument("--allow-shell", action="store_true",
                        help="give the model a run_command tool")
    parser.add_argument("--no-tools", action="store_true",
                        help="start in chat mode")
    parser.add_argument("--restricted", action="store_true",
                        help="restricted sandbox: import, builtin and file "
                             "allowlists, no subprocess")
    parser.add_argument("--no-network", action="store_true",
                        help="cut the sandbox from the internet and drop "
                             "the web tools")
    args = parser.parse_args()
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
                      allow_network: bool) -> str:
    """Shell command starting the workspace MCP server on `root`."""
    command = (f"{shlex.quote(sys.executable)} "
               f"{shlex.quote(str(WORKSPACE_MCP_SERVER))} "
               f"--root {shlex.quote(str(root))}")
    command += " --allow-shell" if allow_shell else ""
    return command + ("" if allow_network else " --no-network")


def sandbox_config(root: Path, allow_network: bool,
                   restricted: bool = False) -> SandboxConfig:
    """Sandbox rooted at the directory freecode was started from."""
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


def read_message() -> str:
    """Read one message; a trailing backslash continues the line."""
    lines = [input("\n> ")]
    while lines[-1].endswith("\\"):
        lines[-1] = lines[-1][:-1]
        lines.append(input("... "))
    return "\n".join(lines).strip()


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
    elif name == "/check":
        if arg in ("on", "off"):
            session.check_work = arg == "on"
        print(f"verification : {'on' if session.check_work else 'off'}")
    elif name == "/diff":
        result = session.conf.sandbox.execute(
            f"print(session_diff(filepath={arg or None!r}))")
        if result.error:
            show_error(result.error)
        else:
            show_diff(result.stdout or "")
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
    elif name == "/tokens":
        show_turn_stats(session.session_in, session.session_out,
                        session.conf.model_name, session.history_tokens())
    elif name == "/clear":
        session.clear()
        print("conversation oubliee")
    else:
        show_error(f"commande inconnue : {name} (voir /help)")
    return True


def repl(session: ChatSession) -> None:
    mode = "agent" if session.use_tools else "chat"
    print(f"freecode sur {session.root} | {session.conf.model_name} | "
          f"mode {mode} | /help pour les commandes")
    while True:
        try:
            line = read_message()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not line:
            continue
        if line.startswith("/"):
            if not run_command(session, line):
                return
            continue
        show_answer(session.turn(line))
        show_turn_stats(session.session_in, session.session_out,
                        session.conf.model_name, session.history_tokens())


def main() -> None:
    args = parse_chat_args()
    check_api_key()
    sandbox = Sandbox(
        command_stdio=workspace_command(args.root, args.allow_shell,
                                        not args.no_network),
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
        repl(ChatSession(conf, args.root, use_tools=not args.no_tools))
    finally:
        sandbox.close()


def entry() -> None:
    run_cli(main)


if __name__ == "__main__":
    entry()
