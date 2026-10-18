"""Per-provider API key rotation."""

from __future__ import annotations

import os

from .registry import PROVIDERS, ProviderSpec


class TokenRotator:
    """Holds each provider's keys and exposes the active one in os.environ."""

    def __init__(
            self, providers: tuple[ProviderSpec, ...] = PROVIDERS) -> None:
        self.keys: dict[str, list[str]] = {}
        self.index: dict[str, int] = {}
        self.round_start: dict[str, int | None] = {}
        for provider in providers:
            raw = (os.environ.get(provider.keys_env)
                   or os.environ.get(provider.api_key_env, ""))
            keys = [key.strip() for key in raw.split(",") if key.strip()]
            self.keys[provider.api_key_env] = keys
            if keys:
                os.environ[provider.keys_env] = ",".join(keys)
            self.reset_key(provider.api_key_env)

    def reset_key(self, key_env: str) -> None:
        """Make the provider's first key active again."""
        self.index[key_env] = 0
        self.round_start[key_env] = None
        if self.keys.get(key_env):
            os.environ[key_env] = self.keys[key_env][0]

    def next_key(self, key_env: str) -> bool:
        """Switch to the next key, wrapping around to the first one.

        Return False once every key failed in a row since the last
        success (`settle`): the provider is then really saturated.
        """
        keys = self.keys.get(key_env, [])
        index = self.index.get(key_env, 0)
        start = self.round_start.get(key_env)
        if start is None:
            start = self.round_start[key_env] = index
        following = (index + 1) % len(keys) if keys else 0
        if len(keys) < 2 or following == start:
            self.round_start[key_env] = None
            return False
        self.index[key_env] = following
        os.environ[key_env] = keys[following]
        return True

    def settle(self, key_env: str) -> None:
        """The active key worked: a later 429 starts a new round."""
        self.round_start[key_env] = None

    def position(self, key_env: str) -> tuple[int, int]:
        """Return (active key number, number of keys)."""
        return (self.index.get(key_env, 0) + 1,
                len(self.keys.get(key_env, [])))
