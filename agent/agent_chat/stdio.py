"""friday --stdio: the chat over stdin/stdout, one JSON object per line.

For an editor extension (vscode/). Received:
  {"type": "message", "text": "..."}   a message, or a /command
  {"type": "approve", "reply": "..."}  the answer to an "approve" request
  {"type": "interrupt"}                stop the running turn
Sent:
  {"type": "ready", "model", "root", "mode", "greeting"}
  {"type": "delta", "text"}            streamed answer text; null restarts it
  {"type": "event", "kind", ...}       step, check, verify, notice, error...
  {"type": "approve", "code"}          asks before running a step
  {"type": "answer", "text", "failed"} the end of a turn
  {"type": "info", "text"}             what a /command printed
  {"type": "busy"}                     a message came while a turn runs
Anything else printed goes to stderr, so stdout only carries the protocol.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import queue
import sys
import threading
from typing import Any, TextIO

from src import latency
from src.chat_session import ChatSession
from src.display_func import greeting, set_listener

from .tui import ERROR_PREFIXES, interrupt_thread


class StdioChat:
    """Runs the turns in a worker thread; the main thread reads stdin."""

    def __init__(self, session: ChatSession, inp: TextIO,
                 out: TextIO) -> None:
        self.session = session
        self.inp = inp
        self.out = out
        self.lock = threading.Lock()
        self.replies: queue.Queue[str] = queue.Queue()
        self.turn_thread: int | None = None
        self.waiting = False
        session.approve = self.approve_step
        session.on_answer = lambda text: self.send(type="delta", text=text)
        set_listener(lambda kind, data: self.send(type="event", kind=kind,
                                                  **data))

    def send(self, **message: Any) -> None:
        with self.lock:
            self.out.write(json.dumps(message, default=str) + "\n")
            self.out.flush()

    def approve_step(self, code: str) -> str | None:
        """Ask the extension; its reply follows approve_step in __main__:
        "" or "o" runs the step, "n" refuses it, "t" allows its commands,
        anything else is an instruction."""
        self.waiting = True
        self.send(type="approve", code=code)
        try:
            reply = self.replies.get().strip()
        finally:
            self.waiting = False
        if reply.lower() in ("", "o", "oui", "y", "yes"):
            return None
        return "" if reply.lower() in ("n", "non", "no") else reply

    def run_turn(self, text: str) -> None:
        self.turn_thread = threading.get_ident()
        try:
            latency.begin(spoken=False)
            answer = self.session.turn(text)
            latency.mark("done")
        except BaseException as error:  # noqa: BLE001
            answer = ("[turn interrupted]"
                      if isinstance(error, KeyboardInterrupt)
                      else f"[turn stopped: {error}]")
        finally:
            self.turn_thread = None
        self.send(type="answer", text=answer,
                  failed=answer.startswith(ERROR_PREFIXES),
                  model=self.session.conf.model_name)

    def run_command(self, line: str) -> bool:
        """A /command, its output sent back as one "info" message."""
        from .__main__ import run_command

        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            keep_going = run_command(self.session, line)
        self.send(type="info", text=printed.getvalue().rstrip())
        return keep_going

    def serve(self) -> None:
        self.send(type="ready", model=self.session.conf.model_name,
                  root=str(self.session.root),
                  mode="agent" if self.session.use_tools else "chat",
                  greeting=greeting())
        for raw in self.inp:
            try:
                message = json.loads(raw)
            except json.JSONDecodeError:
                continue
            kind = message.get("type")
            if kind == "approve":
                self.replies.put(str(message.get("reply", "")))
            elif kind == "interrupt":
                if self.turn_thread is not None:
                    interrupt_thread(self.turn_thread)
                    # An approval being waited for is refused.
                    if self.waiting:
                        self.replies.put("n")
            elif kind == "message":
                text = str(message.get("text", "")).strip()
                if not text:
                    continue
                if self.turn_thread is not None:
                    self.send(type="busy")
                elif text.startswith("/"):
                    if not self.run_command(text):
                        return
                else:
                    threading.Thread(target=self.run_turn, args=(text,),
                                     daemon=True).start()


def run_stdio(session: ChatSession) -> None:
    """Keep the real stdin and stdout for the protocol, on copies of their
    descriptors: everything else printed (by friday or a library) goes to
    stderr, and stdin becomes /dev/null.

    The sandbox forks a worker per step, which closes sys.stdin first;
    were sys.stdin the protocol, the main thread reading it would hold its
    lock and the worker would wait for it forever. Commands run by the
    agent cannot read the protocol either.
    """
    inp = os.fdopen(os.dup(sys.stdin.fileno()), encoding="utf-8")
    out = os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8")
    devnull = os.open(os.devnull, os.O_RDONLY)
    os.dup2(devnull, sys.stdin.fileno())
    os.close(devnull)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr
    try:
        StdioChat(session, inp, out).serve()
    finally:
        set_listener(None)
