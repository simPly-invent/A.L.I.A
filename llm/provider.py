"""LLM provider interface and its OpenAI-compatible HTTP implementation."""

from __future__ import annotations

import json
import os
import re
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

import httpx
from dotenv import load_dotenv

from schemas.llm_result import LLMResult
from schemas.tools.limits import (
    CHARS_PER_TOKEN,
    DEFAULT_TEMPERATURE,
    MAX_TOKENS_PER_REQUEST,
    REQUEST_TIMEOUT_SECONDS,
)

load_dotenv()

DEFAULT_MAX_TOKENS = MAX_TOKENS_PER_REQUEST
# Sent to a local server, which needs no key but some clients expect one.
LOCAL_KEY = "local"
THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)
THINK_END = "</think>"
REMAINING_PREFIX = "x-ratelimit-remaining-"
DURATION = re.compile(
    r"^(?:(\d+)h)?(?:(\d+)m(?!s))?(?:([\d.]+)s)?(?:([\d.]+)ms)?$")


def without_thinking(text: str) -> str:
    """The reply without the reasoning a thinking model left in it: its
    <think> blocks, and whatever comes before a lone </think>."""
    text = THINK_BLOCK.sub("", text)
    if THINK_END in text:
        text = text.rsplit(THINK_END, 1)[1]
    return text.strip("\n")


def parse_duration(value: str) -> float | None:
    """Seconds in a reset header: ``7.66s``, ``2m59.5s``, ``120ms``, ``32``.
    """
    value = value.strip()
    try:
        return float(value)
    except ValueError:
        pass
    match = DURATION.match(value)
    if not value or match is None:
        return None
    hours, minutes, seconds, millis = match.groups()
    return (int(hours or 0) * 3600 + int(minutes or 0) * 60
            + float(seconds or 0) + float(millis or 0) / 1000)


def rate_limits(headers: httpx.Headers) -> dict[str, tuple[int, float | None]]:
    """Remaining quota and its reset delay, per limit the provider reports.

    Groq sends ``x-ratelimit-remaining-tokens`` with
    ``x-ratelimit-reset-tokens``; Mistral sends
    ``x-ratelimit-remaining-tokens-minute`` without a reset, so a
    ``-minute`` limit is assumed to reset within the minute.
    """
    limits = {}
    for name, value in headers.items():
        name = name.lower()
        if not name.startswith(REMAINING_PREFIX):
            continue
        kind = name[len(REMAINING_PREFIX):]
        try:
            remaining = int(float(value))
        except ValueError:
            continue
        reset = parse_duration(headers.get(f"x-ratelimit-reset-{kind}", ""))
        if reset is None and kind.endswith("-minute"):
            reset = 60.0
        limits[kind] = (remaining, reset)
    return limits


def rejected_generation(response: httpx.Response) -> str | None:
    """Recover a native tool call Groq rejected, as a <tool_call> block."""
    if response.status_code != 400:
        return None
    try:
        error = response.json().get("error", {})
    except ValueError:
        return None
    if (error.get("code") != "tool_use_failed"
            or not error.get("failed_generation")):
        return None
    return f"<tool_call>{error['failed_generation']}</tool_call>"


class LLMProvider(ABC):
    """Common interface for every LLM provider."""

    model: str
    api_url: str
    api_key_env: str

    @abstractmethod
    def complete(
        self,
        system: str,
        messages: list[dict],
        stop: list[str] | None = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        temperature: float = DEFAULT_TEMPERATURE,
    ) -> LLMResult:
        """Run one completion and return its text and token usage."""

    def __call__(
        self,
        system: str,
        messages: list[dict],
        stop: list[str] | None = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        temperature: float = DEFAULT_TEMPERATURE,
    ) -> LLMResult:
        """Call `complete`, matching the LLMProtocol signature."""
        return self.complete(
            system,
            messages,
            stop=stop,
            max_tokens=max_tokens,
            temperature=temperature,
        )


class OpenAICompatibleProvider(LLMProvider):
    """Any provider exposing an OpenAI-style /chat/completions endpoint."""

    def __init__(
        self,
        model: str,
        api_url: str,
        api_key_env: str,
        extra_payload: dict[str, Any] | None = None,
        timeout: float = REQUEST_TIMEOUT_SECONDS,
        needs_key: bool = True,
    ) -> None:
        self.model = model
        self.api_url = api_url
        self.api_key_env = api_key_env
        # False for a local server, which ignores the key.
        self.needs_key = needs_key
        self.extra_payload = extra_payload or {}
        self.timeout = timeout
        # Streaming callback: None at each attempt, then the text pieces.
        self.on_delta: Callable[[str | None], None] | None = None

    def complete(
        self,
        system: str,
        messages: list[dict],
        stop: list[str] | None = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        temperature: float = DEFAULT_TEMPERATURE,
    ) -> LLMResult:
        """Call the endpoint with the key currently set in os.environ."""
        key = os.environ.get(self.api_key_env, "").split(",")[0].strip()
        if not key and not self.needs_key:
            key = LOCAL_KEY
        if not key:
            raise RuntimeError(
                f"{self.api_key_env} absente de l'environnement :"
                f" impossible d'interroger {self.model}."
            )
        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": [{"role": "system", "content": system}] + messages,
            **self.extra_payload,
        }
        if stop:
            payload["stop"] = stop

        start = time.monotonic()
        if self.on_delta is not None:
            return self.stream(key, payload, start)
        response = httpx.post(
            self.api_url,
            headers={
                "Authorization": f"Bearer {key}",
                "content-type": "application/json",
            },
            json=payload,
            timeout=self.timeout,
        )
        latency_ms = (time.monotonic() - start) * 1000
        recovered = rejected_generation(response)
        if recovered is not None:
            chars = sum(len(m["content"]) for m in payload["messages"])
            return LLMResult(
                text=recovered,
                input_tokens=chars // CHARS_PER_TOKEN,
                output_tokens=len(recovered) // CHARS_PER_TOKEN,
                latency_ms=latency_ms,
                model_name=self.model,
                api_url=self.api_url,
            )
        response.raise_for_status()
        body = response.json()
        usage = body.get("usage", {})
        return LLMResult(
            text=without_thinking(
                body["choices"][0]["message"].get("content") or ""),
            input_tokens=usage.get("prompt_tokens", 0),
            output_tokens=usage.get("completion_tokens", 0),
            latency_ms=latency_ms,
            model_name=self.model,
            api_url=self.api_url,
            cached_tokens=(usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0,
            rate_limits=rate_limits(response.headers),
        )

    def stream(self, key: str, payload: dict[str, Any],
               start: float) -> LLMResult:
        """complete(), the text handed to on_delta as it is generated."""
        on_delta = self.on_delta
        assert on_delta is not None
        parts: list[str] = []
        usage: dict[str, Any] = {}
        with httpx.stream(
            "POST", self.api_url,
            headers={"Authorization": f"Bearer {key}",
                     "content-type": "application/json"},
            json={**payload, "stream": True}, timeout=self.timeout,
        ) as response:
            if response.status_code >= 400:
                response.read()
                recovered = rejected_generation(response)
                if recovered is not None:
                    on_delta(None)
                    on_delta(recovered)
                    parts.append(recovered)
                else:
                    response.raise_for_status()
            else:
                on_delta(None)
                for line in response.iter_lines():
                    data = line.removeprefix("data:").strip()
                    if not line.startswith("data:") or data == "[DONE]":
                        continue
                    chunk = json.loads(data)
                    # Groq puts the usage under x_groq, others at the top.
                    usage = (chunk.get("usage")
                             or chunk.get("x_groq", {}).get("usage")
                             or usage)
                    for choice in chunk.get("choices") or []:
                        text = (choice.get("delta") or {}).get("content")
                        if text:
                            parts.append(text)
                            on_delta(text)
        text = "".join(parts)
        chars = sum(len(m["content"]) for m in payload["messages"])
        return LLMResult(
            text=without_thinking(text),
            input_tokens=usage.get("prompt_tokens",
                                   chars // CHARS_PER_TOKEN),
            output_tokens=usage.get("completion_tokens",
                                    len(text) // CHARS_PER_TOKEN),
            latency_ms=(time.monotonic() - start) * 1000,
            model_name=self.model,
            api_url=self.api_url,
            cached_tokens=(usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0,
            rate_limits=rate_limits(response.headers),
        )

    def __repr__(self) -> str:
        return f"OpenAICompatibleProvider({self.model!r}, {self.api_url!r})"
