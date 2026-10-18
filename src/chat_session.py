"""Interactive chat on top of the agent loop: one AgentLoop, many turns.

Each user message starts a short Thought / Code / Observation run that ends
when the model answers the user. Key rotation, model fallback, the 413
shrink and the budgets all come from `AgentLoop`; only the history differs:
past turns are compacted to (question, answer, tools used) once they end,
so a long conversation does not drag every old observation along.
"""

from __future__ import annotations

import re
import time
from pathlib import Path

import httpx

from schemas import (
    CHECK_MESSAGE,
    END_CODE,
    SYSTEM_PROMPT_CHAT,
    SYSTEM_PROMPT_CHAT_AGENT,
    AgentLoopConf,
    AgentLoopError,
    MaxIterationsError,
    VERIFIED,
    extract_code,
)
from schemas.models_config import AUTHORIZED_LLM
from schemas.tools.limits import (
    CHAT_ANSWER_CHARS,
    CHAT_HISTORY_CHARS,
    CHAT_MAX_CHECKS,
    CHAT_STALL_STEPS,
    CHARS_PER_TOKEN,
    CHECK_REQUEST_CHARS,
    EXIT_MARGIN_SECONDS,
)
from schemas.tools.tools_agent import (
    NO_FALLBACK,
    fence_open,
    looks_like_tool_call,
    read_label,
)

from .agent_loop import AgentLoop, compact_manual, truncate_history
from .display_func import show_check, show_step

MAX_ACTION_CHARS = 60
WRITE_TOOLS = ("write_file(", "edit_file(", "delete_file(")
WRITES_IN_CODE = re.compile(
    r"""\bopen\([^)]*['"][wax]b?\+?['"]|\.write_(?:text|bytes)\("""
    r"""|\bmkdir\b|\bcp\s|\bmv\s|\btouch\s"""
    r"""|(?<![\d&])>{1,2}\s*(?!/dev/null)[\w./]""")
STALL_MESSAGE = (
    "\n[You ran {steps} steps in a row without changing any file. Stop "
    "exploring: write the next file now, or answer the user with what "
    "blocks you.]"
)


def changes_files(code: str, calls: list[str]) -> bool:
    """True when a step wrote, edited or deleted something."""
    return (any(call.startswith(WRITE_TOOLS) for call in calls)
            or WRITES_IN_CODE.search(code) is not None)


def answer_text(text: str) -> str | None:
    """Text from an `Answer:` line written before any code fence, if any."""
    lines = text.replace(END_CODE, "").splitlines()
    for i, line in enumerate(lines):
        if fence_open(line) is not None:
            return None
        rest = read_label(line, "Answer")
        if rest is not None:
            return "\n".join([rest] + lines[i + 1:]).strip()
    return None


def plain_text(text: str) -> str:
    """The reply without its Thought lines and stop marker."""
    lines = text.replace(END_CODE, "").splitlines()
    return "\n".join(line for line in lines
                     if read_label(line, "Thought") is None).strip()


def tool_calls(code: str, tool_names: list[str]) -> list[str]:
    """Short `tool(args)` labels of the tools called in `code`."""
    if not tool_names:
        return []
    names = "|".join(re.escape(name) for name in tool_names)
    calls = []
    for match in re.finditer(rf"\b({names})\(([^)\n]*)", code):
        args = match.group(2).strip()
        if len(args) > MAX_ACTION_CHARS:
            args = args[:MAX_ACTION_CHARS] + "..."
        calls.append(f"{match.group(1)}({args})")
    return calls


class ChatSession(AgentLoop):
    """Runs one agent turn per user message and keeps a compact history."""

    def __init__(self, conf: AgentLoopConf, root: Path,
                 use_tools: bool = True) -> None:
        super().__init__(conf)
        self.root = root
        self.use_tools = use_tools
        self.check_work = True
        self.preferred_model = conf.model_name
        self.history: list[dict] = []
        self.session_in = self.session_out = 0
        manual = conf.sandbox.get_manual()
        self.manual = compact_manual(manual) if manual else ""
        self.tool_names: list[str] = list(
            getattr(conf.sandbox, "tool_names", []))

    def build_prompt(self) -> str:
        """System prompt of the current mode, manual included with tools."""
        if not self.use_tools:
            return SYSTEM_PROMPT_CHAT.replace("{root}", str(self.root))
        prompt = SYSTEM_PROMPT_CHAT_AGENT.replace("{root}", str(self.root))
        return f"{prompt}\n\n{self.manual}" if self.manual else prompt

    def truncated_view(self, messages: list[dict],
                       last_iter: int) -> list[dict]:
        """Compacted past turns, then the current turn truncated."""
        return self.history + truncate_history(messages, last_iter=last_iter)

    def history_tokens(self) -> int:
        """Estimated size of the compacted history, in tokens."""
        return (sum(len(m["content"]) for m in self.history)
                // CHARS_PER_TOKEN)

    def clear(self) -> None:
        """Forget every past turn."""
        self.history = []

    def reply_to_user(self, text: str) -> str | None:
        """The answer in `text`, or None when it asks to run code."""
        if not self.use_tools:
            return plain_text(text)
        answer = answer_text(text)
        if answer is not None:
            return answer
        if extract_code(text) is None and not looks_like_tool_call(text):
            return plain_text(text) or None
        return None

    def start_turn(self, text: str) -> None:
        """Reset the per-turn state of the loop: deadline, fallbacks."""
        limit = self.conf.max_wall_time_seconds
        self.deadline_at = (time.monotonic() + limit - EXIT_MARGIN_SECONDS
                            if limit is not None else float("inf"))
        if self.conf.model_name != self.preferred_model:
            self.switch_model(self.preferred_model)
            self.rotator.reset_key(self.conf.llm.api_key_env)
        self.system_prompt = self.build_prompt()
        self.task = text
        self.context = ""
        self.handover = False
        self.exhausted = []
        self.paused = False
        self.fallback_models = [] if NO_FALLBACK else [
            model for model in AUTHORIZED_LLM
            if model != self.conf.model_name]

    def check_message(self, request: str) -> str:
        """Ask the model to verify its work against `request`."""
        if len(request) > CHECK_REQUEST_CHARS:
            request = request[:CHECK_REQUEST_CHARS] + " [...]"
        return CHECK_MESSAGE.format(request=request)

    def turn(self, text: str) -> str:
        """Answer one user message, using the tools as many steps as needed.
        """
        start = time.monotonic()
        self.start_turn(text)
        messages: list[dict] = [{"role": "user", "content": text}]
        actions: list[str] = []
        used_in = used_out = 0
        ran_code = False
        checks = 0
        idle_steps = 0
        try:
            for step in range(1, self.conf.max_iterations + 1):
                result, step_in, step_out, _, _ = self.ask_model(
                    step, messages, start, used_in, used_out)
                used_in += step_in
                used_out += step_out
                answer = self.reply_to_user(result.text)
                observation = ""
                if answer is None:
                    code, observation, answer = self.execute(result.text)
                    show_step(step, code, observation)
                    calls = tool_calls(code, self.tool_names)
                    actions += calls
                    ran_code = ran_code or bool(code)
                    idle_steps = (0 if changes_files(code, calls)
                                  else idle_steps + 1)
                    if idle_steps >= CHAT_STALL_STEPS:
                        observation += STALL_MESSAGE.format(steps=idle_steps)
                        idle_steps = 0
                if answer is not None:
                    if answer.lstrip().startswith(VERIFIED):
                        answer = answer.lstrip()[len(VERIFIED):].strip()
                        break
                    if (not self.check_work or not ran_code
                            or checks >= CHAT_MAX_CHECKS):
                        if checks:
                            answer += (f"\n\n[non verifie apres {checks} "
                                       "verification(s)]")
                        break
                    checks += 1
                    show_check(checks, CHAT_MAX_CHECKS)
                    content = self.check_message(text)
                    if observation:
                        content = f"Observation:\n{observation}\n\n{content}"
                    messages += [
                        {"role": "assistant", "content": result.text},
                        {"role": "user", "content": content},
                    ]
                    continue
                messages += [
                    {"role": "assistant", "content": result.text},
                    {"role": "user",
                     "content": f"Observation:\n{observation}"},
                ]
            else:
                raise MaxIterationsError(self.conf.max_iterations)
        except AgentLoopError as error:
            answer = f"[turn stopped: {error}]"
        except httpx.HTTPError as error:
            answer = f"[provider error: {error}]"
        except KeyboardInterrupt:
            answer = "[turn interrupted]"
        finally:
            self.session_in += used_in
            self.session_out += used_out
        self.remember(text, answer, actions)
        return answer

    def remember(self, text: str, answer: str, actions: list[str]) -> None:
        """Store the turn as (question, answer + tools used), within budget.
        """
        stored = answer
        if len(stored) > CHAT_ANSWER_CHARS:
            stored = stored[:CHAT_ANSWER_CHARS] + "\n[... answer truncated]"
        if actions:
            used = ", ".join(dict.fromkeys(actions))
            stored += f"\n[tools used this turn: {used}]"
        self.history += [
            {"role": "user", "content": text},
            {"role": "assistant", "content": stored},
        ]
        while (len(self.history) > 2
               and self.history_tokens() * CHARS_PER_TOKEN
               > CHAT_HISTORY_CHARS):
            del self.history[:2]
