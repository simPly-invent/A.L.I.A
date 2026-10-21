"""Helpers shared by the jarvis CLI."""

from __future__ import annotations

import sys
from collections.abc import Callable
from urllib.parse import urlparse

from llm import has_api_key
from schemas import SandboxConfig, SandboxProtocol
from src.display_func import show_error
from src.sandbox import Sandbox

CHAT_COMPLETIONS_PATH = "/chat/completions"

__all__ = [
    "Sandbox",
    "SandboxConfig",
    "SandboxProtocol",
    "chat_completions_url",
    "check_api_key",
    "is_http_url",
    "run_cli",
    "show_error",
]


def is_http_url(value: str) -> bool:
    """Return True if `value` is an http(s) URL with a host."""
    url = urlparse(value)
    return url.scheme in ("http", "https") and bool(url.netloc)


def chat_completions_url(url: str) -> str:
    """Append /chat/completions to a base URL such as .../openai/v1."""
    url = url.rstrip("/")
    if url.endswith(CHAT_COMPLETIONS_PATH):
        return url
    return url + CHAT_COMPLETIONS_PATH


def check_api_key() -> None:
    """Stop early when no provider has an API key."""
    if not has_api_key():
        raise RuntimeError(
            "aucune cle API dans l'environnement : lance make keys")


def run_cli(main: Callable[[], None]) -> None:
    """Run a CLI entry point and exit with status 1 on any error."""
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
    except Exception as error:
        show_error(f"error: {error}")
        sys.exit(1)
