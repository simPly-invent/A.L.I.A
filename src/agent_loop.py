"""Thought / Code / Observation loop driving the LLM and the sandbox."""

from __future__ import annotations

import re
import threading
import time
from collections.abc import Callable
from typing import TypeVar

import httpx

from llm import (
    SpeedTracker,
    TokenRotator,
    UsageTracker,
    make_llm,
    spec_for_model,
)
from llm.registry import has_key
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
    DOWN_DAILY_SECONDS,
    DOWN_OTHER_SECONDS,
    DOWN_SECONDS,
    MAX_RETRY_AFTER_SECONDS,
    MAX_WAITS,
    MAX_LIMITS_CHARS,
    MAX_LIST_CHARS,
    MAX_LITERAL_CHARS,
    MAX_OBS_CHARS,
    MAX_OLD_CODE_CHARS,
    MAX_EMPTY_RESPONSES,
    MAX_WAIT_WITH_FALLBACK_SECONDS,
    NORMAL,
    LoopProfile,
    PAUSE_BEFORE_ABORT_SECONDS,
    FALLBACK_STATUSES,
    INTERRUPT_POLL_SECONDS,
    REQUEST_TIMEOUT_SECONDS,
    LOCAL_REQUEST_TIMEOUT_SECONDS,
)
from schemas.models_config import AUTHORIZED_LLM, MODEL_RATE_LIMITS
from schemas.tools.tools_agent import (
    DEBUG_FALLBACK,
    NO_FALLBACK,
    echo_last_expression,
)

from .display_func import (
    show_llm_debug,
    show_pause,
    show_switch,
)

T = TypeVar("T")


def pause(seconds: float) -> None:
    """time.sleep in short slices: an interruption raised in this thread
    (Esc Esc in the TUI) is only delivered between two of them."""
    end = time.monotonic() + seconds
    while (left := end - time.monotonic()) > 0:
        time.sleep(min(left, INTERRUPT_POLL_SECONDS))


def interruptible(call: Callable[[], T]) -> T:
    """Run `call` in a helper thread and wait for it in short slices.

    A thread blocked in a request cannot be interrupted until the request
    returns, up to its whole timeout; waiting from here, the interruption
    lands at once and the abandoned request ends on its own.
    """
    outcome: dict[str, object] = {}

    def target() -> None:
        try:
            outcome["result"] = call()
        except BaseException as error:  # noqa: BLE001  (re-raised below)
            outcome["error"] = error

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    while thread.is_alive():
        thread.join(INTERRUPT_POLL_SECONDS)
    if "error" in outcome:
        raise outcome["error"]  # type: ignore[misc]
    return outcome["result"]  # type: ignore[return-value]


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


STRING_LITERAL = re.compile(
    r'("""|\'\'\')(.*?)\1|(["\'])((?:\\.|(?!\3)[^\\\n])*)\3', re.DOTALL)


def shorten_code(text: str, max_literal: int = MAX_LITERAL_CHARS,
                 max_chars: int = MAX_OLD_CODE_CHARS) -> str:
    """An old step of the model, with its long strings elided.

    The bulk of a step is the content it passed to write_file or
    edit_file: the file is on disk, so the history only needs the call. The
    Thought line comes first and survives the final cut.
    """
    def elide(match: re.Match) -> str:
        quote = match.group(1) or match.group(3)
        body = match.group(2) if match.group(1) else match.group(4)
        if len(body) <= max_literal:
            return match.group(0)
        return f"{quote}<{len(body)} chars elided>{quote}"

    text = STRING_LITERAL.sub(elide, text)
    if len(text) > max_chars:
        cut = len(text) - max_chars
        text = f"{text[:max_chars]}\n[... {cut} chars truncated]"
    return text


def truncate_history(messages: list[dict],
                     last_iter: int = INTACT_TURNS,
                     max_obs_chars: int = MAX_OBS_CHARS) -> list[dict]:
    """Keep the task and the last turns intact, shorten older steps.

    Older observations keep their first `max_obs_chars`; older model
    steps keep their Thought and calls, without the long strings.
    """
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
        elif message["role"] == "assistant":
            message = {**message, "content": shorten_code(text)}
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
DAILY_LIMIT = re.compile(r"per ?day|daily|\b(?:RPD|TPD)\b", re.I)
LIMIT_KIND = re.compile(r"on ([\w ]+\((\w+)\)): Limit (\d+), Used (\d+), "
                        r"Requested (\d+)")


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


def minute_limit(response: httpx.Response) -> tuple[str, int] | None:
    """("rpm" | "tpm", limit) when a 429 names a per-minute limit."""
    match = LIMIT_KIND.search(response.text)
    if match is None or match.group(2).upper() not in ("RPM", "TPM"):
        return None
    return match.group(2).lower(), int(match.group(3))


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
        # How much of the turn the model sees and how long its replies may
        # be: NORMAL, or INTENSE in the chat's /intense mode.
        self.profile: LoopProfile = NORMAL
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
        # Last x-ratelimit-* headers per key: {kind: (remaining, reset_at)}
        self.quotas: dict[str, dict[str, tuple[int, float | None]]] = {}
        self.usage = UsageTracker(MODEL_RATE_LIMITS)
        # Seconds per request of each model: the slow ones come last.
        self.speed = SpeedTracker()
        # For /bench: 429s per model, and the models that gave up with
        # their last status, until one of them answers again.
        self.rate_limits: dict[str, int] = {}
        self.down: dict[str, str] = {}
        # When each model in `down` may be tried again (time.monotonic()).
        self.down_until: dict[str, float] = {}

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

    def available_models(self) -> list[str]:
        """The authorized models, minus those without a key and those
        that failed and are not due to be tried again yet."""
        now = time.monotonic()
        for model, until in list(self.down_until.items()):
            if until <= now:
                del self.down_until[model]
                self.down.pop(model, None)
        return [model for model in AUTHORIZED_LLM
                if model not in self.down_until
                and has_key(spec_for_model(model))]

    def mark_down(self, model: str, status: int | str,
                  response: httpx.Response | None) -> None:
        """Take `model` out of the list until its limit resets."""
        self.down[model] = str(status)
        seconds = DOWN_OTHER_SECONDS
        if status == 429 and response is not None:
            delay = retry_after(response) or 0.0
            daily = DAILY_LIMIT.search(response.text) is not None
            seconds = max(delay, DOWN_DAILY_SECONDS if daily
                          else DOWN_SECONDS)
        self.down_until[model] = time.monotonic() + seconds

    def time_left(self) -> float:
        """Seconds left before the deadline, output margin included."""
        return self.deadline_at - time.monotonic()

    def fallback_pool(self, models: list[str]) -> list[str]:
        """The models a turn may fall back to: all of them by default."""
        return models

    def handle_unavailable(self, status: int | str,
                           response: httpx.Response | None = None) -> None:
        """Try the next key, then wait or switch model; raise when stuck."""
        model = self.conf.model_name
        key_env = self.conf.llm.api_key_env

        if status == 429 and self.rotator.next_key(key_env):
            return

        delay = retry_after(response) if response is not None else None
        # Waiting only pays off when no other model can answer now.
        # With the pause set to 0, the last model is not waited for either.
        max_wait = (MAX_WAIT_WITH_FALLBACK_SECONDS
                    if self.fallback_models or not PAUSE_BEFORE_ABORT_SECONDS
                    else MAX_RETRY_AFTER_SECONDS)
        if (status == 429 and delay is not None
                and delay <= max_wait
                and self.waits < MAX_WAITS and self.time_left() > delay):
            self.waits += 1
            pause(delay)
            return

        if NO_FALLBACK and self.waits < MAX_WAITS:
            self.waits += 1
            pause(min(WAIT_SECONDS, max(self.time_left(), 0)))
            self.rotator.reset_key(key_env)
            return

        self.exhausted.append(f"{model} ({status})")
        self.mark_down(model, status, response)
        self.fallback_models = [m for m in self.fallback_models
                                if m in self.fallback_pool(
                                    self.available_models())]
        if (not self.fallback_models and not NO_FALLBACK and not self.paused
                and PAUSE_BEFORE_ABORT_SECONDS > 0
                and self.time_left() > PAUSE_BEFORE_ABORT_SECONDS):
            self.paused = True
            show_pause(PAUSE_BEFORE_ABORT_SECONDS)
            pause(PAUSE_BEFORE_ABORT_SECONDS)
            self.fallback_models = self.speed.rank(self.fallback_pool(
                self.available_models() or list(AUTHORIZED_LLM)))
        if not self.fallback_models:
            raise NoModelAvailableError(self.exhausted)
        self.switch_model(self.fallback_models.pop(0))
        self.rotator.reset_key(self.conf.llm.api_key_env)
        self.handover = True
        show_switch(status, self.conf.model_name, self.conf.api_url)

    def bench(self) -> str:
        """Per model: 429s hit and state; then how many can still answer.

        A model is valid when its provider has a key and it did not give
        up (keys and waits exhausted) since it last answered.
        """
        width = max(len(model) for model in AUTHORIZED_LLM) + 2
        lines = [f"{'modele':{width}}{'429':>5}  etat"]
        valid = 0
        for model in AUTHORIZED_LLM:
            if not has_key(spec_for_model(model)):
                state = "aucune cle"
            elif model in self.down:
                state = f"indisponible ({self.down[model]})"
            else:
                state = "ok"
                valid += 1
            if model == self.conf.model_name:
                state += " (actif)"
            lines.append(f"{model:{width}}"
                         f"{self.rate_limits.get(model, 0):>5}  {state}")
        lines.append(f"{valid}/{len(AUTHORIZED_LLM)} modeles valides")
        return "\n".join(lines)

    def key_id(self) -> str:
        """The active key and model: limits are counted per key and model.
        """
        key_env = self.conf.llm.api_key_env
        return (f"{key_env}#{self.rotator.position(key_env)[0]}"
                f"|{self.conf.model_name}")

    def request_tokens(self, view: list[dict]) -> int:
        """Estimated input tokens of a request carrying `view`."""
        return (len(self.system_prompt)
                + sum(len(m["content"]) for m in view)) // CHARS_PER_TOKEN

    def record_quota(self, result: LLMResult) -> None:
        """Remember what the provider says is left for the active key."""
        if not result.rate_limits:
            return
        now = time.monotonic()
        self.quotas[self.key_id()] = {
            kind: (remaining, now + reset if reset is not None else None)
            for kind, (remaining, reset) in result.rate_limits.items()}

    def quota_wait(self, needed: int) -> float:
        """Seconds until the headers say the active key can take `needed`.

        A token limit is short when it cannot hold the request's input; a
        request limit when nothing is left. Only limits with a known reset
        count: without one there is nothing to wait for.
        """
        quota = self.quotas.get(self.key_id())
        if not quota:
            return 0.0
        now = time.monotonic()
        wait = 0.0
        for kind, (remaining, reset_at) in quota.items():
            short = remaining < (needed if "tokens" in kind else 1)
            if short and reset_at is not None and reset_at > now:
                wait = max(wait, reset_at - now)
        return wait

    def anticipate_limits(self, view: list[dict]) -> None:
        """Avoid a foreseeable 429: wait briefly or rotate the key.

        Two sources: the provider's last x-ratelimit headers, and the local
        count of the last minute against the known limits (for providers
        that send no headers). A short wait is spent on the same key; a
        long one (a daily limit) moves to the next key. With no other key
        the request goes out and the usual 429 handling takes over.
        """
        needed = self.request_tokens(view)
        wait = max(self.quota_wait(needed),
                   self.usage.wait(self.key_id(), self.conf.model_name,
                                   needed))
        if wait <= 0:
            return
        key_env = self.conf.llm.api_key_env
        if wait <= MAX_RETRY_AFTER_SECONDS and self.time_left() > wait:
            pause(wait)
            self.quotas.pop(self.key_id(), None)
        else:
            self.rotator.next_key(key_env)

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
            self.anticipate_limits(view)
            slot = self.key_id()
            try:
                request_start = time.monotonic()
                self.total_requests += 1
                result = self.send(view, used_out + step_out)
                self.record_quota(result)
                self.usage.record(slot, result.input_tokens
                                  + result.output_tokens)
                elapsed_ms = (time.monotonic() - request_start) * 1000
                step_in += result.input_tokens
                step_out += result.output_tokens
                self.cached_in = getattr(self, "cached_in", 0) + result.cached_tokens
                self.last_context = result.input_tokens
                if DEBUG_FALLBACK:
                    show_llm_debug(step, self.conf.model_name,
                                   self.conf.api_url, self.system_prompt,
                                   result.text)
                if not result.text.strip() and empty < MAX_EMPTY_RESPONSES:
                    empty += 1
                    retries += 1
                    continue
                self.speed.record(self.conf.model_name, elapsed_ms / 1000,
                                  result.output_tokens)
                self.handover = False
                self.paused = False
                self.rotator.settle(self.conf.llm.api_key_env)
                self.down.pop(self.conf.model_name, None)
                self.down_until.pop(self.conf.model_name, None)
                self.context += result.text
                return result, step_in, step_out, retries, elapsed_ms
            except httpx.HTTPStatusError as error:
                status = error.response.status_code
                if status == 429:
                    model = self.conf.model_name
                    self.rate_limits[model] = (
                        self.rate_limits.get(model, 0) + 1)
                    self.usage.record(slot, 0)
                    limit = minute_limit(error.response)
                    if limit is not None:
                        self.usage.learn(slot, *limit)
                    else:
                        self.usage.learn_from_usage(slot)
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
            cap = (LOCAL_REQUEST_TIMEOUT_SECONDS
                   if not getattr(self.conf.llm, "needs_key", True)
                   else REQUEST_TIMEOUT_SECONDS)
            self.conf.llm.timeout = min(cap, self.time_left())
        llm = self.conf.llm
        max_tokens = self.output_cap(used_out)
        return interruptible(lambda: llm(
            prompt, view, stop=STOP_SEQUENCES, max_tokens=max_tokens,
        ))

    def execute(self, text: str) -> tuple[str, str, str | None]:
        """Run the code found in `text`; return input, output, final answer.
        """
        extracted = extract_code(text)
        if extracted is None:
            return "", NO_CODE_MESSAGE, None
        result = self.conf.sandbox.execute(
            echo_last_expression(extracted.code))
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
        max_steps = self.conf.max_iterations
        steps_left = (None if max_steps is None
                      else max_steps - step + 1)
        limit = self.conf.max_input_tokens
        low_tokens = (limit is not None
                      and used_in >= limit * LAST_CALL_TOKEN_RATIO)
        low_steps = steps_left is not None and steps_left <= LAST_CALL_STEPS
        if not low_steps and not low_tokens:
            return ""
        left = steps_left if steps_left is not None else "a few"
        return "\n" + LAST_CALL_MESSAGE.format(left=left)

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
        per_request = self.profile.request_tokens
        if limit is None:
            return per_request
        return max(1, min(per_request, limit - used_out))

    def truncated_view(self, messages: list[dict],
                       last_iter: int) -> list[dict]:
        """History sent to the model, keeping `last_iter` turns intact."""
        return truncate_history(messages, last_iter=last_iter,
                                max_obs_chars=self.profile.old_obs_chars)

    def fit_view(self, messages: list[dict], used_in: int) -> list[dict]:
        """Largest truncated history that fits the input budget and cap."""
        limit = self.conf.max_input_tokens
        for last_iter in range(self.profile.intact_turns, 0, -1):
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
