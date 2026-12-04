"""Budgets and settings of the agent loop."""

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CHAT_MAX_ITERATIONS: int | None = None  # None = no step limit
CHAT_MAX_INPUT_TOKENS = 3_000_000
CHAT_MAX_OUTPUT_TOKENS = 200_000
CHAT_MAX_WALL_TIME_SECONDS: int | None = None  # None = no time limit
CHAT_SANDBOX_TIMEOUT_SECONDS = 300
CHAT_HISTORY_CHARS = 60_000
CHAT_ANSWER_CHARS = 8_000
CHAT_MAX_CHECKS = 3
# Times an answer that does not match the facts of the turn (no file
# changed, tests failing, ...) is sent back to the model, before it is
# shown to the user with the problems left.
CHAT_VERIFY_ROUNDS = 2
CHAT_STALL_STEPS = 6
# The same step with the same result this many times stops the turn.
CHAT_REPEAT_STEPS = 3
# An edit run again unchanged in one turn: warned the 2nd time, the turn
# stops at CHAT_REPEAT_EDITS. A file still not parsing after
# CHAT_BROKEN_EDITS edits in a row: warned, the turn stops at twice that.
CHAT_REPEAT_EDITS = 3
CHAT_BROKEN_EDITS = 3
CHECK_REQUEST_CHARS = 1_000
WORKSPACE_MCP_SERVER = PROJECT_ROOT / "mcp_tools_workspace.py"
NETWORK_IMPORTS = [
    "urllib", "urllib.*", "http", "http.*", "html", "html.*",
    "socket", "ssl", "base64",
]

CHAT_LIMITS = {
    "iterations": CHAT_MAX_ITERATIONS,
    "input": CHAT_MAX_INPUT_TOKENS,
    "output": CHAT_MAX_OUTPUT_TOKENS,
    "wall_time": CHAT_MAX_WALL_TIME_SECONDS,
}

MAX_TOKENS_PER_REQUEST = 8192
DEFAULT_TEMPERATURE = 0.0

EXIT_MARGIN_SECONDS = 10
# Longest stretch the turn thread spends in one blocking call (a request,
# a pause), so that an interruption from the TUI lands this fast.
INTERRUPT_POLL_SECONDS = 0.1
REQUEST_TIMEOUT_SECONDS = 60.0
# A local model may be loaded first, then reads the prompt at a few
# hundred tokens per second on a small machine.
LOCAL_REQUEST_TIMEOUT_SECONDS = 300.0
MAX_EMPTY_RESPONSES = 2
MAX_WAITS = 3
MAX_RETRY_AFTER_SECONDS = 30.0
WAIT_SECONDS = 20.0
# Pause when every model of the session's list is down, before trying
# them all once more. 0: no pause, the turn stops at once (the list
# already skips the models that hit a limit).
PAUSE_BEFORE_ABORT_SECONDS = 0.0
FALLBACK_STATUSES = {400, 404, 408, 413, 429, 500, 502, 503, 504}
# A model that failed leaves the session's list of models this long
# (or as long as its 429 asks, when longer): every turn then starts on a
# model that answers instead of walking the exhausted ones again.
DOWN_SECONDS = 60.0
DOWN_DAILY_SECONDS = 3600.0
DOWN_OTHER_SECONDS = 300.0
# A 429 asking to wait longer than this moves to the next model at once
# when one is left, instead of waiting.
MAX_WAIT_WITH_FALLBACK_SECONDS = 5.0
MAX_LIST_CHARS = 70
MAX_LIMITS_CHARS = 900
LAST_CALL_STEPS = 2
LAST_CALL_TOKEN_RATIO = 0.8

INTACT_TURNS = 10
MAX_OBS_CHARS = 100
MAX_OLD_CODE_CHARS = 600
MAX_LITERAL_CHARS = 80
CHARS_PER_TOKEN = 4
BUDGET_MARGIN = 0.9


@dataclass(frozen=True)
class LoopProfile:
    """How hard one turn of the chat loop works: its budgets, how much of
    the turn the model sees, and when the loop stops it or sends it back.
    """

    name: str
    max_input_tokens: int | None
    max_output_tokens: int | None
    # max_tokens of each request.
    request_tokens: int
    # Last steps kept whole in the view, and what is kept of an older
    # observation.
    intact_turns: int
    old_obs_chars: int
    stall_steps: int
    # False: steps without a file change only bring warnings, never stop.
    stall_stops: bool
    repeat_steps: int
    repeat_edits: int
    broken_edits: int
    verify_rounds: int
    max_checks: int
    history_chars: int
    answer_chars: int
    # The model keeps a checklist the loop pins in every request, and it
    # may not finish while an item is left (up to plan_rounds times).
    plan: bool
    plan_rounds: int
    # Steps between two reviews of the plan; None: no review.
    review_every: int | None
    # Models in the order of models.json (the largest first), not the
    # fastest first.
    strongest_first: bool
    # Every step runs without asking the user: commands, installs, and the
    # steps /confirm would stop. /confirm and /commands are kept as they
    # are, and apply again once back to the normal loop.
    auto_approve: bool


NORMAL = LoopProfile(
    name="normal",
    max_input_tokens=CHAT_MAX_INPUT_TOKENS,
    max_output_tokens=CHAT_MAX_OUTPUT_TOKENS,
    request_tokens=MAX_TOKENS_PER_REQUEST,
    intact_turns=INTACT_TURNS,
    old_obs_chars=MAX_OBS_CHARS,
    stall_steps=CHAT_STALL_STEPS,
    stall_stops=True,
    repeat_steps=CHAT_REPEAT_STEPS,
    repeat_edits=CHAT_REPEAT_EDITS,
    broken_edits=CHAT_BROKEN_EDITS,
    verify_rounds=CHAT_VERIFY_ROUNDS,
    max_checks=CHAT_MAX_CHECKS,
    history_chars=CHAT_HISTORY_CHARS,
    answer_chars=CHAT_ANSWER_CHARS,
    plan=False,
    plan_rounds=0,
    review_every=None,
    strongest_first=False,
    auto_approve=False,
)

# /intense: for big projects. No step or time limit, budgets twenty times
# larger, a much wider view of the turn, a plan the model cannot leave
# unfinished, only a strict loop (same step, same result) stops it, and
# nothing waits for the user's approval.
INTENSE = LoopProfile(
    name="intense",
    max_input_tokens=60_000_000,
    max_output_tokens=4_000_000,
    request_tokens=16_384,
    intact_turns=30,
    old_obs_chars=1_500,
    stall_steps=20,
    stall_stops=False,
    repeat_steps=6,
    repeat_edits=6,
    broken_edits=5,
    verify_rounds=8,
    max_checks=8,
    history_chars=240_000,
    answer_chars=24_000,
    plan=True,
    plan_rounds=6,
    review_every=15,
    strongest_first=True,
    auto_approve=True,
)

# Mentor panel of the TUI (/watch): the project is polled every
# WATCH_POLL_SECONDS, a change is reviewed once nothing moved for
# WATCH_QUIET_SECONDS, and two reviews are WATCH_COOLDOWN_SECONDS apart at
# least, so a free-tier quota is not spent on every keystroke.
WATCH_POLL_SECONDS = 1.0
WATCH_QUIET_SECONDS = 3.0
WATCH_COOLDOWN_SECONDS = 30.0
WATCH_RETRY_SECONDS = 60.0
# Models the mentor tries for one review before pausing.
WATCH_MAX_MODELS = 3
WATCH_DIFF_CHARS = 12_000
WATCH_MAX_FILE_BYTES = 200_000
WATCH_MAX_FILES = 5_000
WATCH_MAX_TOKENS = 1024
WATCH_NOTES = 3
WATCH_NOTE_CHARS = 300
