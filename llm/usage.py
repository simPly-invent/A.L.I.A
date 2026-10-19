"""Client-side estimate of each key's per-minute usage.

Not every provider reports its quota in headers (Gemini's OpenAI endpoint
does not), so the loop counts what it sent itself: requests and tokens
per (key, model) over a sliding minute. The ceilings come from
`models.json` (`rate_limits`) when declared there, otherwise they are
learned from the 429s: the exact limit when the error states it, else the
usage seen at the moment of the 429.
"""

from __future__ import annotations

import time
from collections import deque

WINDOW_SECONDS = 60.0
KINDS = ("rpm", "tpm")


class UsageTracker:
    """Sliding-minute usage and known per-minute limits, per slot.

    A slot is one API key used with one model: providers count their
    limits per model, and each key has its own quota.
    """

    def __init__(self, limits: dict[str, dict[str, int]] | None = None
                 ) -> None:
        """`limits`: {model: {"rpm": n, "tpm": n}} declared in config."""
        self.declared = limits or {}
        self.learned: dict[str, dict[str, int]] = {}
        self.events: dict[str, deque[tuple[float, int]]] = {}

    def window(self, slot: str, now: float) -> deque[tuple[float, int]]:
        """The slot's (time, tokens) events of the last minute."""
        events = self.events.setdefault(slot, deque())
        while events and events[0][0] <= now - WINDOW_SECONDS:
            events.popleft()
        return events

    def limits(self, slot: str, model: str) -> dict[str, int]:
        """Lowest known limit of each kind: declared or learned."""
        merged = dict(self.declared.get(model, {}))
        for kind, value in self.learned.get(slot, {}).items():
            merged[kind] = min(value, merged.get(kind, value))
        return merged

    def record(self, slot: str, tokens: int,
               now: float | None = None) -> None:
        """Count one request (failed ones too) and the tokens it used."""
        now = time.monotonic() if now is None else now
        self.window(slot, now).append((now, tokens))

    def learn(self, slot: str, kind: str, limit: int) -> None:
        """Keep `limit` for `kind` if it is lower than what is known."""
        known = self.learned.setdefault(slot, {})
        known[kind] = max(1, min(limit, known.get(kind, limit)))

    def learn_from_usage(self, slot: str, now: float | None = None) -> None:
        """A 429 that does not say which limit: the minute's usage is one.

        The failed request is already recorded, so the requests that did
        get through are one less. Under two requests the 429 says nothing
        about a per-minute limit (a daily quota, a burst), so nothing is
        learned.
        """
        now = time.monotonic() if now is None else now
        events = self.window(slot, now)
        if len(events) < 2:
            return
        self.learn(slot, "rpm", len(events) - 1)
        tokens = sum(used for _, used in events)
        if tokens:
            self.learn(slot, "tpm", tokens)

    def wait(self, slot: str, model: str, needed: int,
             now: float | None = None) -> float:
        """Seconds before a request of `needed` tokens fits the limits."""
        now = time.monotonic() if now is None else now
        limits = self.limits(slot, model)
        events = self.window(slot, now)
        wait = 0.0
        rpm = limits.get("rpm")
        if rpm is not None and len(events) >= rpm:
            # The oldest requests must leave the window first.
            wait = events[len(events) - rpm][0] + WINDOW_SECONDS - now
        tpm = limits.get("tpm")
        # A request bigger than the whole limit never fits: waiting is
        # useless, the 413 / request-too-large shrink deals with it.
        if tpm is not None and needed <= tpm:
            excess = sum(used for _, used in events) + needed - tpm
            for at, used in events:
                if excess <= 0:
                    break
                excess -= used
                wait = max(wait, at + WINDOW_SECONDS - now)
        return max(wait, 0.0)
