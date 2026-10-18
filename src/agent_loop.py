"""Thought / Code / Observation loop driving the LLM and the sandbox."""

from __future__ import annotations

import re
import time

import httpx

from llm import TokenRotator, make_llm, spec_for_model
from schemas import (
    STOP_SEQUENCES,
    AgentLoopConf,
    ExecutionResult,
    MaxInputTokensError,
    MaxOutputTokensError,
    MaxWallTimeError,
    NoModelAvailableError,
    create_newcontext,
    extract_code,
)
from schemas.llm_result import LLMResult
from schemas.tools.limits import (
    WAIT_SECONDS,
    CHARS_PER_TOKEN,
    INTACT_TURNS,
    LAST_CALL_STEPS,
    LAST_CALL_TOKEN_RATIO,
    BUDGET_MARGIN,
    MAX_RETRY_AFTER_SECONDS,
    MAX_WAITS,
    MAX_LIMITS_CHARS,
    MAX_LIST_CHARS,
    MAX_OBS_CHARS,
    MAX_EMPTY_RESPONSES,
    MAX_TOKENS_PER_REQUEST,
    PAUSE_BEFORE_ABORT_SECONDS,
    FALLBACK_STATUSES,
    REQUEST_TIMEOUT_SECONDS,
)
from schemas.models_config import AUTHORIZED_LLM
from schemas.tools.tools_agent import (
    DEBUG_FALLBACK,
    NO_FALLBACK,
)

from .display_func import (
    show_key_rotation,
    show_llm_debug,
    show_pause,
    show_switch,
    show_wait,
)

NO_CODE_MESSAGE = (
    "No valid code block was found in the model's response. "
    "Reply with one Thought line, then one ```py code block."
)
LAST_CALL_MESSAGE = (
    "[Budget almost spent: {left} step(s) left. If your answer is ready, "
    "submit it now with final_answer(...).]"
)


def shorten_lists(text: str, max_chars: int = MAX_LIST_CHARS) -> str:
    """Keep only the first entries of every `[...]` enumeration in `text`."""
    parts = []
    pos = 0
    while (start := text.find("[", pos)) != -1:
        end = text.find("]", start)
        if end == -1:
            break
        inner = text[start + 1:end]
        parts.append(text[pos:start + 1])
        if len(inner) > max_chars:
            cut = inner.rfind(", ", 0, max_chars)
            if cut == -1:
                cut = max_chars
            dropped = inner[cut:].count(",")
            inner = f"{inner[:cut]}, ... +{dropped} more"
        parts.append(inner)
        pos = end
    parts.append(text[pos:])
    return "".join(parts)


def compact_manual(manual: str, max_chars: int = MAX_LIMITS_CHARS,
                   max_list_chars: int = MAX_LIST_CHARS) -> str:
    """Shrink the manual's limits section, keeping tool signatures intact.

    The bulk of that section is a handful of long allowlists, so they are
    the only thing shortened: cutting the section at a fixed length would
    drop what comes after them (allowed directories, the network ban, the
    `final_answer` contract), which is what the model actually needs.
    """
    limits, _, tools = manual.partition("\n")
    tools = tools.strip("\n")
    full_length = len(limits)
    limits = shorten_lists(limits, max_list_chars)
    if len(limits) > max_chars:
        limits = (
            limits[:max_chars]
            + f"... (truncated, {full_length} chars total)"
        )
    return f"{limits}\n\n{tools}" if tools else limits


def truncate_history(messages: list[dict],
                     last_iter: int = INTACT_TURNS,
                     max_obs_chars: int = MAX_OBS_CHARS) -> list[dict]:
    """Keep the task and the last turns intact, shorten older observations."""
    task, rest = messages[0], messages[1:]
    kept = max(last_iter, 1) * 2
    older, recent = rest[:-kept], rest[-kept:]

    view = [task]
    for message in older:
        text = message["content"]
        if message["role"] == "user" and len(text) > max_obs_chars:
            cut = len(text) - max_obs_chars
            message = {
                **message,
                "content": f"{text[:max_obs_chars]}\n[... {cut} chars "
                           "truncated]",
            }
        view.append(message)
    return view + recent


def format_observation(result: ExecutionResult) -> str:
    """Turn everything the sandbox returned into text for the LLM."""
    parts = []
    if result.stdout:
        parts.append(result.stdout.rstrip("\n"))
    if result.stderr:
        parts.append(f"stderr:\n{result.stderr.rstrip()}")
    if result.error:
        parts.append(f"error: {result.error}")
    if result.timed_out:
        parts.append(
            "[timeout: execution was stopped, the output above is partial]")
    if result.truncated:
        parts.append(
            "[output truncated: print less, e.g. a slice or a summary]")
    return "\n".join(parts) or "(no output: use print() to see values)"


RETRY_IN = re.compile(r"try again in (?:(\d+)m(?!s))?(?:([\d.]+)s|([\d.]+)ms)")
RETRY_DELAY = re.compile(r'"retryDelay":\s*"([\d.]+)s"')
LIMIT_KIND = re.compile(r"on ([\w ]+\((\w+)\)): Limit (\d+), Used (\d+), "
                        r"Requested (\d+)")
ORGANIZATION = re.compile(r"organization `([^`]+)`")


def retry_after(response: httpx.Response) -> float | None:
    """Seconds the provider asks to wait before retrying, if it says."""
    try:
        return float(response.headers.get("retry-after", ""))
    except ValueError:
        pass
    text = response.text
    if match := RETRY_IN.search(text):
        minutes, seconds, millis = match.groups()
        return (int(minutes or 0) * 60 + float(seconds or 0)
                + float(millis or 0) / 1000)
    if match := RETRY_DELAY.search(text):
        return float(match.group(1))
    return None


def rate_limit_detail(response: httpx.Response) -> str:
    """Which limit a 429 hit, e.g. ``TPM 5800+3000/6000 org_01ab``."""
    parts = []
    if match := LIMIT_KIND.search(response.text):
        _, kind, limit, used, requested = match.groups()
        parts.append(f"{kind} {used}+{requested}/{limit}")
    if match := ORGANIZATION.search(response.text):
        parts.append(match.group(1))
    return " ".join(parts)


def request_too_large(response: httpx.Response) -> bool:
    """True when the request alone exceeds the per-minute limit."""
    match = LIMIT_KIND.search(response.text)
    return match is not None and int(match.group(5)) > int(match.group(3))


def provider_name(model: str) -> str | None:
    """Name of the provider serving `model`, or None if it is unknown."""
    try:
        return spec_for_model(model).name
    except ValueError:
        return None


class AgentLoop:
    """Model calls, key rotation, fallbacks and budgets of the agent."""

    def __init__(self, conf: AgentLoopConf) -> None:
        self.conf = conf
        self.request_cap: int | None = None
        self.pinned_url: str | None = conf.api_url_override
        self.pinned_provider: str | None = (
            provider_name(conf.model_name) if self.pinned_url else None)
        self.rotator: TokenRotator = TokenRotator()
        self.fallback_models: list[str] = []
        self.exhausted: list[str] = []
        self.paused = False
        self.handover = False
        self.waits = 0
        self.total_requests = 0
        self.context = ""
        self.task = ""
        self.system_prompt = conf.system_prompt
        self.deadline_at = float("inf")

    def switch_model(self, model: str) -> None:
        """Replace the LLM, its model name and its URL together.

        An endpoint pinned with --provider-url is reused only for a model
        of the same provider; another provider needs its own URL.
        """
        self.request_cap = None
        same_provider = (self.pinned_provider is not None
                         and provider_name(model) == self.pinned_provider)
        self.conf.llm = make_llm(model, self.pinned_url if same_provider
                                 else None)
        self.conf.model_name = model
        self.conf.api_url = self.conf.llm.api_url

    def time_left(self) -> float:
        """Seconds left before the deadline, output margin included."""
        return self.deadline_at - time.monotonic()

    def handle_unavailable(self, status: int | str,
                           response: httpx.Response | None = None) -> None:
        """Try the next key, then wait or switch model; raise when stuck."""
        model = self.conf.model_name
        key_env = self.conf.llm.api_key_env

        if status == 429 and self.rotator.next_key(key_env):
            detail = rate_limit_detail(response) if response else ""
            show_key_rotation(*self.rotator.position(key_env), model, status,
                              detail)
            return

        delay = retry_after(response) if response is not None else None
        if (status == 429 and delay is not None
                and delay <= MAX_RETRY_AFTER_SECONDS
                and self.waits < MAX_WAITS and self.time_left() > delay):
            self.waits += 1
            show_wait(status, delay, model, "Retry-After")
            time.sleep(delay)
            return

        if NO_FALLBACK and self.waits < MAX_WAITS:
            self.waits += 1
            show_wait(status, WAIT_SECONDS, model)
            time.sleep(min(WAIT_SECONDS, max(self.time_left(), 0)))
            self.rotator.reset_key(key_env)
            return

        self.exhausted.append(f"{model} ({status})")
        if (not self.fallback_models and not NO_FALLBACK and not self.paused
                and self.time_left() > PAUSE_BEFORE_ABORT_SECONDS):
            self.paused = True
            show_pause(PAUSE_BEFORE_ABORT_SECONDS)
            time.sleep(PAUSE_BEFORE_ABORT_SECONDS)
            self.fallback_models = list(AUTHORIZED_LLM)
        if not self.fallback_models:
            raise NoModelAvailableError(self.exhausted)
        self.switch_model(self.fallback_models.pop(0))
        self.rotator.reset_key(self.conf.llm.api_key_env)
        self.handover = True
        show_switch(status, self.conf.model_name, self.conf.api_url)

    def ask_model(self, step: int, messages: list[dict], start: float,
                  used_in: int, used_out: int) -> tuple:
        """Send one step's request, retrying through keys and models.

        Return (result, input tokens, output tokens, retries, time in ms).
        """
        view = self.build_view(step, messages, used_in)
        self.check_budget(start, used_in, used_out)
        retries = empty = self.waits = 0
        step_in = step_out = 0
        while True:
            self.check_budget(start, used_in + step_in, used_out + step_out)
            try:
                request_start = time.monotonic()
                self.total_requests += 1
                result = self.send(view, used_out + step_out)
                elapsed_ms = (time.monotonic() - request_start) * 1000
                step_in += result.input_tokens
                step_out += result.output_tokens
                if DEBUG_FALLBACK:
                    show_llm_debug(step, self.conf.model_name,
                                   self.conf.api_url, self.system_prompt,
                                   result.text)
                if not result.text.strip() and empty < MAX_EMPTY_RESPONSES:
                    empty += 1
                    retries += 1
                    continue
                self.handover = False
                self.paused = False
                self.rotator.settle(self.conf.llm.api_key_env)
                self.context += result.text
                return result, step_in, step_out, retries, elapsed_ms
            except httpx.HTTPStatusError as error:
                status = error.response.status_code
                too_large = status == 413 or (
                    status == 429 and request_too_large(error.response))
                if too_large and self.shrink_request(error.response, view):
                    view = self.build_view(step, messages, used_in + step_in)
                    retries += 1
                    continue
                if status not in FALLBACK_STATUSES:
                    raise
                if status != 503:
                    retries += 1
                self.handle_unavailable(status, error.response)
            except httpx.RequestError:
                retries += 1
                self.check_budget(start, used_in + step_in,
                                  used_out + step_out)
                self.handle_unavailable("reseau")

    def send(self, view: list[dict], used_out: int) -> LLMResult:
        """Call the current LLM once, with the handover note if needed."""
        prompt = self.system_prompt
        if self.handover:
            prompt += "\n\n" + create_newcontext(self.context, self.task)
        if hasattr(self.conf.llm, "timeout"):
            self.conf.llm.timeout = min(REQUEST_TIMEOUT_SECONDS,
                                        self.time_left())
        return self.conf.llm(
            prompt, view, stop=STOP_SEQUENCES,
            max_tokens=self.output_cap(used_out),
        )

    def execute(self, text: str) -> tuple[str, str, str | None]:
        """Run the code found in `text`; return input, output, final answer.
        """
        extracted = extract_code(text)
        if extracted is None:
            return "", NO_CODE_MESSAGE, None
        result = self.conf.sandbox.execute(extracted.code)
        final_answer = result.final_answer
        if final_answer is not None:
            output = result.stdout or ""
        else:
            output = format_observation(result)
        if extracted.note:
            output = f"[extraction: {extracted.note}]\n{output}"
        return extracted.code, output, final_answer

    def build_view(self, step: int, messages: list[dict],
                   used_in: int) -> list[dict]:
        """History fitting the budget, plus the last-call warning.

        The warning is added to the copy sent to the model, never to
        `messages`: a note baked into the history would still announce
        its own step count several turns later.
        """
        view = self.fit_view(messages, used_in)
        note = self.last_call_note(step, used_in)
        if note and view and view[-1]["role"] == "user":
            view = view[:-1] + [
                {**view[-1], "content": view[-1]["content"] + note}]
        return view

    def last_call_note(self, step: int, used_in: int) -> str:
        """Warn the model when few steps or input tokens are left.

        Called when step `step` is about to be sent, so that step still
        counts as available.
        """
        steps_left = self.conf.max_iterations - step + 1
        limit = self.conf.max_input_tokens
        low_tokens = (limit is not None
                      and used_in >= limit * LAST_CALL_TOKEN_RATIO)
        if steps_left > LAST_CALL_STEPS and not low_tokens:
            return ""
        return "\n" + LAST_CALL_MESSAGE.format(left=steps_left)

    def shrink_request(self, response: httpx.Response,
                       view: list[dict]) -> bool:
        """Learn a smaller request cap from a 413; False if already minimal."""
        size = (len(self.system_prompt)
                + sum(len(m["content"]) for m in view)) // CHARS_PER_TOKEN
        limit = re.search(r"Limit (\d+)", response.text)
        cap = int(int(limit.group(1)) * 0.9) if limit else int(size * 0.7)
        cap = min(cap, size - 1)
        if self.request_cap is not None and cap >= self.request_cap:
            return False
        self.request_cap = cap
        return True

    def output_cap(self, used_out: int) -> int:
        """Return max_tokens for the next request from the output budget."""
        limit = self.conf.max_output_tokens
        if limit is None:
            return MAX_TOKENS_PER_REQUEST
        return max(1, min(MAX_TOKENS_PER_REQUEST, limit - used_out))

    def truncated_view(self, messages: list[dict],
                       last_iter: int) -> list[dict]:
        """History sent to the model, keeping `last_iter` turns intact."""
        return truncate_history(messages, last_iter=last_iter)

    def fit_view(self, messages: list[dict], used_in: int) -> list[dict]:
        """Largest truncated history that fits the input budget and cap."""
        limit = self.conf.max_input_tokens
        for last_iter in range(INTACT_TURNS, 0, -1):
            view = self.truncated_view(messages, last_iter)
            chars = (len(self.system_prompt)
                     + sum(len(m["content"]) for m in view))
            estimate = chars // CHARS_PER_TOKEN
            in_budget = (limit is None
                         or used_in + estimate <= limit * BUDGET_MARGIN)
            under_cap = (self.request_cap is None
                         or estimate <= self.request_cap)
            if in_budget and under_cap:
                return view
        if not in_budget and limit is not None:
            raise MaxInputTokensError(used_in + estimate, limit)
        return view

    def check_budget(self, start: float, used_in: int,
                     used_out: int) -> None:
        """Raise a budget error when a token or time limit is reached."""
        if (self.conf.max_input_tokens is not None
                and used_in >= self.conf.max_input_tokens):
            raise MaxInputTokensError(used_in, self.conf.max_input_tokens)
        if (self.conf.max_output_tokens is not None
                and used_out >= self.conf.max_output_tokens):
            raise MaxOutputTokensError(used_out,
                                       self.conf.max_output_tokens)
        if self.time_left() <= 0:
            elapsed = time.monotonic() - start
            raise MaxWallTimeError(
                elapsed, self.conf.max_wall_time_seconds or elapsed)
