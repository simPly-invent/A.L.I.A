"""Providers and models, read from `models.json` at the repository root.

`models.json` lists the models served on this machine (Ollama), so friday
runs fully offline; `models.remote.json` the hosted providers, chosen with
FRIDAY_MODELS=remote (or FRIDAY_MODELS=<path> for another file).

The file holds two flat maps — one endpoint URL and one model list per
provider name — and the `ProviderConfig` objects the rest of the code uses
are built from them. The key variables follow from the provider's name
(`groq` -> `GROQ_API_KEY` / `GROQ_API_KEYS`), so adding a provider is a JSON
edit: no provider is named in this module, in the registry or in the loop.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from pydantic import BaseModel, Field, model_validator

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_ENV = "FRIDAY_MODELS"
MODEL_FILES = {"local": PROJECT_ROOT / "models.json",
               "remote": PROJECT_ROOT / "models.remote.json"}
LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
CLI_SCHEME = "claude-code:"


class ProviderConfig(BaseModel):
    """One OpenAI-compatible provider and the models it serves."""

    name: str
    api_url: str
    api_key_env: str = Field(
        ..., description="env var holding one key, or several comma-separated")
    keys_env: str = Field(
        ..., description="plural env var, read before api_key_env")
    models: tuple[str, ...]
    extra_payload: dict[str, Any] = Field(
        default_factory=dict,
        description="fields added to every request body of this provider")
    model_payloads: dict[str, dict[str, Any]] = Field(
        default_factory=dict,
        description="fields added to the requests of one model, over "
                    "extra_payload")
    local: bool = Field(
        False, description="served on this machine (Ollama, LM Studio, "
                           "mlx_lm.server): no API key needed")
    cli: bool = Field(
        False, description="answered by the claude CLI (URL "
                           "claude-code://cli): the user's Claude login, "
                           "no API key")


def models_file() -> Path:
    """The models file FRIDAY_MODELS names: "local" (default), "remote",
    or a path."""
    choice = os.environ.get(MODELS_ENV, "").strip() or "local"
    return MODEL_FILES.get(choice, Path(choice).expanduser())


MODELS_FILE = models_file()


def is_local_url(url: str) -> bool:
    """True when `url` points to this machine."""
    return urlparse(url).hostname in LOCAL_HOSTS


def is_cli_url(url: str) -> bool:
    """True for the Claude Code provider: claude-code://cli."""
    return url.startswith(CLI_SCHEME)


class ModelsConfig(BaseModel):
    """Contents of `models.json`: the URLs, the models, the extra payloads."""

    api_urls: dict[str, str]
    models: dict[str, tuple[str, ...]]
    extra_payload: dict[str, dict[str, Any]] = Field(
        default_factory=dict,
        description="fields added to the requests of a provider or of one "
                    "model (model wins)")
    rate_limits: dict[str, dict[str, int]] = Field(
        default_factory=dict,
        description="per-minute limits of a provider or of one model "
                    "(model wins); unlisted ones are learned from 429s")
    roles: dict[str, tuple[str, ...]] = Field(
        default_factory=dict,
        description="models for a side job, the first available one "
                    "answers: intent (reads each message), fast (spoken "
                    "general questions), vision (read_image), voice (code "
                    "and tables said in words), transcript (fixes what Whisper "
                    "heard), mentor (the /watch panel, tried first), verdict (judges "
                    "whether a message is dumb, before the turn), recap "
                    "(summarizes the turns dropped from the history), simple "
                    "(easy requests, else fast), complex (hard requests, "
                    "and the ladder a struggling turn climbs), ack (the "
                    "phrase said while a spoken request starts)")

    @model_validator(mode="after")
    def check_providers_match(self) -> ModelsConfig:
        """Every provider needs a URL and a model, and the other way round."""
        missing_models = set(self.api_urls) - set(self.models)
        missing_urls = set(self.models) - set(self.api_urls)
        if missing_models or missing_urls:
            raise ValueError(
                f"{MODELS_FILE.name}: no model for {sorted(missing_models)}, "
                f"no api_url for {sorted(missing_urls)}")
        unknown = (set(self.extra_payload) - set(self.api_urls)
                   - set(self.model_names))
        if unknown:
            raise ValueError(
                f"{MODELS_FILE.name}: extra_payload for unknown provider(s) "
                f"or model(s) {sorted(unknown)}")
        unknown = (set(self.rate_limits) - set(self.api_urls)
                   - set(self.model_names))
        if unknown:
            raise ValueError(
                f"{MODELS_FILE.name}: rate_limits for unknown provider(s) or "
                f"model(s) {sorted(unknown)}")
        kinds = {kind for limits in self.rate_limits.values()
                 for kind in limits} - {"rpm", "tpm"}
        if kinds:
            raise ValueError(f"{MODELS_FILE.name}: rate_limits accepts rpm "
                             f"and tpm, not {sorted(kinds)}")
        empty = [name for name, models in self.models.items() if not models]
        if empty:
            raise ValueError(f"{MODELS_FILE.name}: no model listed for "
                             f"{sorted(empty)}")
        unknown = {model for models in self.roles.values()
                   for model in models} - set(self.model_names)
        if unknown:
            raise ValueError(f"{MODELS_FILE.name}: roles name model(s) not "
                             f"listed in models: {sorted(unknown)}")
        duplicates = [model for model in self.model_names
                      if self.model_names.count(model) > 1]
        if duplicates:
            raise ValueError(f"{MODELS_FILE.name}: model served by two "
                             f"providers: {sorted(set(duplicates))}")
        return self

    @property
    def model_limits(self) -> dict[str, dict[str, int]]:
        """Per-minute limits of every model: its provider's, then its own.
        """
        limits: dict[str, dict[str, int]] = {}
        for provider, models in self.models.items():
            for model in models:
                merged: dict[str, int] = {
                    **self.rate_limits.get(provider, {}),
                    **self.rate_limits.get(model, {})}
                if merged:
                    limits[model] = merged
        return limits

    @property
    def model_names(self) -> list[str]:
        """Every authorized model, in file order."""
        return [model
                for models in self.models.values()
                for model in models]

    @property
    def providers(self) -> tuple[ProviderConfig, ...]:
        """Build one provider per entry of `api_urls`, in file order."""
        return tuple(
            ProviderConfig(
                name=name,
                api_url=api_url,
                api_key_env=f"{name.upper()}_API_KEY",
                keys_env=f"{name.upper()}_API_KEYS",
                models=self.models[name],
                extra_payload=self.extra_payload.get(name, {}),
                model_payloads={
                    model: self.extra_payload[model]
                    for model in self.models[name]
                    if model in self.extra_payload},
                local=is_local_url(api_url),
                cli=is_cli_url(api_url),
            )
            for name, api_url in self.api_urls.items()
        )


def load_models_config(path: Path = MODELS_FILE) -> ModelsConfig:
    """Read and validate `models.json`, exit with a clear message if broken."""
    try:
        with open(path) as file:
            return ModelsConfig.model_validate(json.load(file))
    except FileNotFoundError:
        raise SystemExit(f"{path.name}: file not found at {path}") from None
    except json.JSONDecodeError as e:
        raise SystemExit(f"{path.name}: invalid JSON "
                         f"(line {e.lineno}, column {e.colno}): {e.msg}"
                         ) from None
    except ValueError as e:
        raise SystemExit(f"{path.name}: invalid config: {e}") from None


MODELS_CONFIG = load_models_config()
PROVIDERS: tuple[ProviderConfig, ...] = MODELS_CONFIG.providers
AUTHORIZED_LLM: list[str] = MODELS_CONFIG.model_names
MODEL_RATE_LIMITS: dict[str, dict[str, int]] = MODELS_CONFIG.model_limits
ROLES: dict[str, tuple[str, ...]] = MODELS_CONFIG.roles
# Every model runs on this machine (no key needed), but for the claude
# CLI, which uses the user's own login.
ALL_LOCAL = all(provider.local or provider.cli for provider in PROVIDERS)
