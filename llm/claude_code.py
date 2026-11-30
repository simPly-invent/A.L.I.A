"""Claude through the Claude Code CLI: the user's subscription, no API key.

A model named ``claude-code:<alias>`` in models.json (provider URL
``claude-code://cli``) is answered by ``claude -p --model <alias>``, the
same login as the terminal. The CLI runs as a plain model: its own tools,
CLAUDE.md, hooks, plugins and MCP servers are turned off, Friday's system
prompt replaces Claude Code's, and nothing is saved as a session.

Each call is one run of the CLI, about two seconds before the first
word: the history is sent whole on stdin, as the OpenAI-style providers
send it whole in each request. With on_delta set, the text is handed over
as it is written (stream-json), for the voice to start reading at once.
The CLI knows no stop sequence: the text is cut where one appears and
the run is stopped, as an API would do.

Failures are raised as the httpx errors the agent loop already handles:
a timeout as httpx.ReadTimeout, a usage limit as a 429, anything else
as a 503, so the loop falls back to the next model.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable
from typing import Any

import httpx

from schemas.llm_result import LLMResult
from schemas.tools.limits import (
    CHARS_PER_TOKEN,
    DEFAULT_TEMPERATURE,
    REQUEST_TIMEOUT_SECONDS,
)

from .provider import DEFAULT_MAX_TOKENS, LLMProvider

CLI = "claude"
MODEL_PREFIX = "claude-code:"
# Options of models.json's extra_payload turned into CLI flags.
PAYLOAD_FLAGS = {"effort": "--effort", "fallback_model": "--fallback-model"}
LIMIT_WORDS = ("limit", "quota", "rate")
HISTORY_INTRO = ("Here is the conversation so far. Write only the "
                 "assistant's next message, without any tag.")


def cli_available() -> bool:
    """True when the claude CLI is installed."""
    return shutil.which(CLI) is not None


def render_prompt(messages: list[dict]) -> str:
    """The history as one prompt: a lone message as it is, several as a
    tagged transcript, since the CLI takes a single user message."""
    if len(messages) == 1 and messages[0]["role"] == "user":
        return messages[0]["content"]
    turns = "\n\n".join(
        f"<{m['role']}>\n{m['content']}\n</{m['role']}>" for m in messages)
    return f"{HISTORY_INTRO}\n\n{turns}"


def first_stop(text: str, stop: list[str]) -> int | None:
    """Where the first stop sequence of `text` starts, if any."""
    found = [i for i in (text.find(s) for s in stop) if i >= 0]
    return min(found) if found else None


def fake_response(status: int, url: str, message: str) -> httpx.Response:
    """An HTTP response for a CLI failure, for the loop's error paths."""
    return httpx.Response(status, text=message,
                          request=httpx.Request("POST", url))


class ClaudeCodeProvider(LLMProvider):
    """A Claude model answered by the local claude CLI."""

    def __init__(self, model: str, api_url: str, api_key_env: str,
                 extra_payload: dict[str, Any] | None = None,
                 timeout: float = REQUEST_TIMEOUT_SECONDS) -> None:
        self.model = model
        self.alias = model.removeprefix(MODEL_PREFIX)
        self.api_url = api_url
        # No key: the CLI uses its own login. The key rotator finds none.
        self.api_key_env = api_key_env
        # Hosted: callers pick their remote timeouts.
        self.needs_key = True
        self.extra_payload = extra_payload or {}
        self.timeout = timeout
        # Streaming callback: None at each attempt, then the text pieces.
        self.on_delta: Callable[[str | None], None] | None = None

    def command(self, system: str) -> list[str]:
        """The CLI run: a bare model with Friday's system prompt."""
        cmd = [CLI, "-p", "--model", self.alias, "--system-prompt", system,
               "--tools", "", "--safe-mode", "--setting-sources", "",
               "--strict-mcp-config", "--disable-slash-commands",
               "--no-session-persistence", "--output-format", "stream-json",
               "--verbose", "--include-partial-messages"]
        for key, flag in PAYLOAD_FLAGS.items():
            if key in self.extra_payload:
                cmd += [flag, str(self.extra_payload[key])]
        return cmd

    def complete(
        self,
        system: str,
        messages: list[dict],
        stop: list[str] | None = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        temperature: float = DEFAULT_TEMPERATURE,
    ) -> LLMResult:
        """Run the CLI once; max_tokens and temperature are not settable
        there and are ignored."""
        if not cli_available():
            raise RuntimeError(
                f"commande {CLI} introuvable : installe Claude Code et "
                f"connecte-toi ({CLI} puis /login) pour utiliser {self.model}.")
        prompt = render_prompt(messages)
        on_delta = self.on_delta
        stop = stop or []
        start = time.monotonic()
        process = subprocess.Popen(
            self.command(system), stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            cwd=tempfile.gettempdir())
        timed_out = threading.Event()

        def on_timeout() -> None:
            timed_out.set()
            process.kill()

        timer = threading.Timer(self.timeout, on_timeout)
        timer.start()
        try:
            assert process.stdin and process.stdout
            process.stdin.write(prompt)
            process.stdin.close()
            text, result = self.read_events(process, stop, on_delta)
        finally:
            timer.cancel()
            if process.poll() is None:
                process.kill()
            process.wait()
        if timed_out.is_set():
            raise httpx.ReadTimeout(f"{self.model} : pas de reponse en "
                                    f"{self.timeout:.0f} s")
        if result is not None and result.get("is_error"):
            self.raise_failure(str(result.get("result") or result))
        if result is None and not text:
            error = (process.stderr.read() if process.stderr else "").strip()
            self.raise_failure(error or f"{CLI} s'est arrete sans reponse")
        usage = (result or {}).get("usage") or {}
        input_tokens = (usage.get("input_tokens", 0)
                        + usage.get("cache_creation_input_tokens", 0)
                        + usage.get("cache_read_input_tokens", 0))
        return LLMResult(
            text=text,
            input_tokens=input_tokens or (len(system) + len(prompt))
            // CHARS_PER_TOKEN,
            cached_tokens=usage.get("cache_read_input_tokens", 0),
            output_tokens=usage.get("output_tokens",
                                    len(text) // CHARS_PER_TOKEN),
            latency_ms=(time.monotonic() - start) * 1000,
            model_name=self.model,
            api_url=self.api_url,
        )

    def read_events(
        self, process: subprocess.Popen, stop: list[str],
        on_delta: Callable[[str | None], None] | None,
    ) -> tuple[str, dict | None]:
        """The answer's text and the final result event, from the CLI's
        stream-json lines. Text is held back while it may be the start of
        a stop sequence, and the run stopped once one is written."""
        assert process.stdout
        text = ""
        sent = 0
        hold = max((len(s) for s in stop), default=1) - 1
        if on_delta is not None:
            on_delta(None)
        for line in process.stdout:
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if event.get("type") == "result":
                if on_delta is not None and sent < len(text):
                    on_delta(text[sent:])
                return text, event
            if event.get("type") != "stream_event":
                continue
            delta = event.get("event", {}).get("delta") or {}
            if delta.get("type") != "text_delta":
                continue
            text += delta.get("text", "")
            cut = first_stop(text, stop)
            if cut is not None:
                text = text[:cut]
                if on_delta is not None and sent < len(text):
                    on_delta(text[sent:])
                process.kill()
                return text, {}
            ready = max(sent, len(text) - hold)
            if on_delta is not None and ready > sent:
                on_delta(text[sent:ready])
                sent = ready
        if on_delta is not None and sent < len(text):
            on_delta(text[sent:])
        return text, None

    def raise_failure(self, message: str) -> None:
        """Raise a CLI failure as the HTTP error the loop handles."""
        status = (429 if any(w in message.lower() for w in LIMIT_WORDS)
                  else 503)
        response = fake_response(status, self.api_url, message)
        raise httpx.HTTPStatusError(f"{self.model} : {message}",
                                    request=response.request,
                                    response=response)

    def __repr__(self) -> str:
        return f"ClaudeCodeProvider({self.model!r})"
