"""How fast each model answers, measured on the session's own requests.

Every request that succeeds updates its model's time, an exponential
moving average kept across sessions in SPEED_FILE. A model slower than
SLOW_REQUEST_SECONDS goes to the end of the list of models to use: at the
start of a turn (unless one was chosen with --model-name or /model) and
when a limit makes friday switch model. Among the others, the order of
models.json stays the preference, so the fastest small model does not
replace a better one that answers in time. A measure older than
SPEED_TTL_SECONDS is forgotten, so a model that was slow once is tried
again.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

SPEED_FILE = Path(os.environ.get(
    "FRIDAY_SPEED_FILE",
    Path.home() / ".local" / "share" / "friday" / "speed.json"))
SLOW_REQUEST_SECONDS = 3.0
# A longer answer counts as several requests: writing a file takes longer
# than a Thought and a read_file on any model.
TOKENS_PER_REQUEST = 300
SPEED_WEIGHT = 0.3
SPEED_TTL_SECONDS = 24 * 3600


class SpeedTracker:
    """Seconds per request of each model, and the models ranked by them."""

    def __init__(self, path: Path = SPEED_FILE) -> None:
        self.path = path
        # {model: [seconds per request, time.time() of the last measure]}
        self.seconds: dict[str, list[float]] = {}
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError):
            data = {}
        now = time.time()
        if isinstance(data, dict):
            self.seconds = {
                model: [float(value[0]), float(value[1])]
                for model, value in data.items()
                if isinstance(value, list) and len(value) == 2
                and now - float(value[1]) < SPEED_TTL_SECONDS}

    def record(self, model: str, seconds: float, output_tokens: int) -> None:
        """Count one successful request of `model`."""
        sample = seconds / max(1.0, output_tokens / TOKENS_PER_REQUEST)
        known = self.seconds.get(model)
        average = (sample if known is None
                   else known[0] + SPEED_WEIGHT * (sample - known[0]))
        self.seconds[model] = [average, time.time()]
        self.save()

    def slow(self, model: str) -> bool:
        """True when `model` was measured slower than the limit lately."""
        known = self.seconds.get(model)
        return (known is not None and known[0] > SLOW_REQUEST_SECONDS
                and time.time() - known[1] < SPEED_TTL_SECONDS)

    def rank(self, models: list[str]) -> list[str]:
        """`models` in their order, the slow ones moved to the end (the
        least slow first)."""
        fast = [model for model in models if not self.slow(model)]
        slow = sorted((model for model in models if self.slow(model)),
                      key=lambda model: self.seconds[model][0])
        return fast + slow

    def save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(
                {model: [round(value[0], 3), round(value[1])]
                 for model, value in self.seconds.items()}))
        except OSError:
            pass
