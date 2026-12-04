"""Helpers shared by the friday CLI."""

from __future__ import annotations

import sys
from collections.abc import Callable
from urllib.parse import urlparse

import httpx

from llm import has_api_key
from llm.claude_code import cli_available
from schemas.models_config import ALL_LOCAL, PROVIDERS
from schemas import SandboxConfig, SandboxProtocol
from src.display_func import show_error
from src.sandbox import Sandbox

CHAT_COMPLETIONS_PATH = "/chat/completions"
LOCAL_CHECK_TIMEOUT_SECONDS = 3.0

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
    """Stop early when no model can answer: no API key for the hosted
    providers, or the local server down when every model is local."""
    if ALL_LOCAL:
        check_local_server()
    elif not has_api_key():
        raise RuntimeError(
            "aucune cle API dans l'environnement : lance make keys "
            "(ou FRIDAY_MODELS=local pour les modeles locaux)")


def check_local_server() -> None:
    """Stop early when the local server (Ollama) does not answer or has
    none of the models of models.json; warn about the missing ones.
    With the claude CLI listed too, the local server is only warned
    about: Claude still answers."""
    local = [provider for provider in PROVIDERS if provider.local]
    if not local:
        return
    claude = any(provider.cli for provider in PROVIDERS) and cli_available()
    local_models = [model for provider in local for model in provider.models]
    base = local[0].api_url.split("/v1/")[0]
    try:
        response = httpx.get(f"{base}/api/tags",
                             timeout=LOCAL_CHECK_TIMEOUT_SECONDS)
        response.raise_for_status()
        pulled = {model["name"] for model in response.json()["models"]}
    except (httpx.HTTPError, ValueError, KeyError) as error:
        if claude:
            show_error(f"le serveur local ne repond pas sur {base} : seuls "
                       "les modeles claude-code repondront")
            return
        raise RuntimeError(
            f"le serveur local ne repond pas sur {base} ({error}) : lance "
            "'brew services start ollama', ou 'make local' pour tout "
            "installer") from None
    missing = [model for model in local_models
               if model not in pulled and f"{model}:latest" not in pulled]
    if len(missing) == len(local_models) and not claude:
        raise RuntimeError("aucun modele de models.json n'est telecharge : "
                           "lance 'make local'")
    if missing:
        show_error(f"modeles locaux absents (ignores) : {', '.join(missing)}"
                   " -- 'make local' les telecharge")


def run_cli(main: Callable[[], None]) -> None:
    """Run a CLI entry point and exit with status 1 on any error."""
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
    except Exception as error:
        show_error(f"error: {error}")
        sys.exit(1)
