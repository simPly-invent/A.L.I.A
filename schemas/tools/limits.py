"""Budgets and settings of the agent loop."""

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
