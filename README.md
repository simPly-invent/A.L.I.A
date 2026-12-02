*Friday — by mobenais. It is built on Agent Smith, a project of the 42
curriculum: jarvis, Friday's first version, started from its base, then
came Alia (A.L.I.A, Assistante Logicielle Intelligente et Attentive), and
Friday has since grown well beyond it.*

# Friday

Friday is a coding assistant for the terminal. Start it in any directory and
talk to it: it reads, searches and edits the files of that directory, can look
things up on the web, and runs every step as Python code in a sandbox. It
answers aloud with a French voice, and `/talk` turns it into a voice
conversation.

How every part works, pipeline by pipeline: [DOCUMENTATION.md](DOCUMENTATION.md).

## Table of Contents

- [Install](#install)
- [Usage](#usage)
- [How a turn works](#how-a-turn-works)
- [Tools](#tools)
- [Sandbox Design](#sandbox-design)
- [Resources](#resources)

## Install

```bash
make install        # uv sync, asks for the API keys, adds the `friday` alias
make local          # Ollama and the local models of models.json (~8 GB)
source ~/.zshrc
```

Friday runs **fully locally** by default: the models of `models.json` are
served on this machine by Ollama (`make local` installs it and downloads
them), no API key and no network needed. On 8 GB of memory they are 3-4B
models: slower (10-30 s an answer) and weaker than hosted ones, and the
voice is Piper rather than XTTS, to leave its 2 GB to the model.
`FRIDAY_MODELS=remote` uses the hosted providers of `models.remote.json`
instead (keys from `make keys`).

The pieces can be run on their own:

```bash
make keys           # (re)enter the API keys, stored in .env (chmod 600)
make alias          # add or update the `friday` alias in ~/.zshrc
make voice          # download the voices reading the answers and Whisper for /talk (~600 MB, ~2 GB more on Apple Silicon)
sh uninstall.sh     # remove the command and the alias; asks before removing the install, history, voices and models (--yes: all)
```

`make keys` asks for every `*_API_KEY` of `.env.example` (Groq, Gemini,
Mistral). Several keys of one provider go on one line, separated by commas: on a
429 the next one is used. An empty answer keeps the current key.

## Usage

```bash
cd ~/some/project
friday                                # agent mode on the current directory
friday --model-name <model>           # see /models
friday --allow-shell                  # run system commands without asking first
friday --no-network                   # no internet, no web tools
friday --no-tools                     # plain chat, no file access
friday --no-voice                     # do not read the answers aloud
friday --root path/to/project         # another directory than the current one
```

From the repository, `make chat` does the same on the repository itself.

In the chat:

| Command        | Effect                                              |
|----------------|-----------------------------------------------------|
| `/agent`       | agent mode: the model reads and edits files (default) |
| `/chat`        | plain conversation, no tools (fewer tokens)         |
| `/check [on\|off]` | verify the result against the request before finishing (default on) |
| `/diff [path]` | colored diff of what friday changed, no tokens used |
| `/undo` | put back the files the last turn wrote, edited or deleted; repeat it to go further back. A file changed since that turn is left alone |
| `/commands [on\|off]` | ask before each step that runs a system command (default on, off with `--allow-shell`) |
| `/allow [command]` | list the commands that never ask (in `~/.config/friday/allowed_commands`), or add one: `git status` also allows `git status -s`. Answer `t` in the approval to always allow the commands of that step |
| `/disallow command` | remove a command from that list |
| `/diagnostics [on\|off]` | append the compiler/linter report to each step that edits files (default on) |
| `/voice [on\|off\|piper\|kokoro\|xtts]` | toggle the voice (or set it; `piper`, `kokoro` or `xtts` switches the engine at once and turns the voice on, as `--tts piper|kokoro|xtts` does at launch): reads the final answer aloud, code left out; an answer that is only code is not read (default on, off with `--no-voice`). The default voice is Kokoro-82M's French "siwis" (about 330 MB, Apache 2.0): natural and light, it starts at once. Where Kokoro is not installed, or with `--tts piper` / `/voice piper`, Piper's French "pierre", fast and light. With `--tts xtts` or `/voice xtts`, on Apple Silicon, an XTTS-v2 voice (`XTTS_VOICE` in `src/speech.py`, see `xtts_voices.json`) on the GPU (about 2 GB, non-commercial CPML license): it warms up once, for about a minute, a bar replacing the prompt meanwhile, then stays loaded. `make voice` downloads them; without either, `say` on macOS (Thomas, or `FRIDAY_VOICE`), `espeak` elsewhere |
| `/talk [on\|off]` (Ctrl+T) | conversation by voice: the prompt gives way to a listening panel, what you say is transcribed locally by Whisper (`small`, `STT_MODEL` in `src/listen.py`) and cleaned of background noise first; the message is sent when you stay silent for about 1 second (`SEND_SILENCE_SECONDS`), 0.6 s after a finished sentence. A spoken general question ("c'est quoi un tuple ?") goes to a quicker model (the `fast` role of the models file, or `FRIDAY_FAST_MODEL`), and a message still unanswered after 1.2 s gets a short reply written for it by haiku ("Allez, on lance les tests !"). The answer is short and spoken, written word by word as it is read; speak over friday to cut her off: she stops, keeps in mind what you heard of her answer, and answers what you say instead ("stop", "attends" only silence her; `FRIDAY_BARGE=off` turns this off). Saying "au revoir Friday" (or "fin de l'écoute", "stop") ends `/talk`. Typed messages are not affected. Full-screen interface only; macOS asks once for the microphone permission of the terminal |
| `/history [word]` | past conversations, newest first, or those containing a word; every exchange is saved in `~/.local/share/friday/history/` |
| `/resume n` | take back conversation `n` of `/history`: friday gets its context again, and what follows is added to it |
| `/model [name]`| show or change the model                            |
| `/models`      | list the allowed models                             |
| `/keys`        | API key rotation per provider                       |
| `/tokens`      | tokens used and history size                        |
| `/bench`       | 429s per model, and how many models can still answer |
| `/latence`     | seconds from your message to the first word, the first sound and the end, for the last turns |
| `/clear`       | forget the conversation                             |
| `/exit`        | quit (or Ctrl+D)                                    |

A line ending with `\` continues on the next one.

## How a turn works

Each message starts a Thought -> Code -> Observation loop (`src/chat_session.py`
on top of `src/agent_loop.py`) that ends when the model writes `Answer:`.

1. **Prompt.** `SYSTEM_PROMPT_CHAT_AGENT` (`schemas/tools/prompts.py`) followed by
   the sandbox manual, generated from the connected MCP server, so the tool list
   is never hardcoded.
2. **Call.** `make_llm(model)` (`llm/registry.py`) builds an OpenAI-compatible
   client for the model's provider. Generation stops on `<end_code>` so the model
   cannot invent an observation.
3. **Extraction.** `extract_code` (`schemas/tools/tools_agent.py`) accepts a Python
   block and several other tool-call formats, converted into Python calls; every
   liberty taken is reported back to the model.
4. **Execution.** The code runs in the sandbox; stdout, stderr, errors, timeouts
   and truncation become the next observation.
5. **Provider failures.** On 429 the next key of the provider is used; when a
   provider is exhausted the loop switches to the next model of `models.json`
   with a handover note. A 413 shrinks the history.
6. **Verification.** When the turn changed the project or ran something in
   it (a file written, a command, a program, an install), the answer is not
   final yet: it gets the request back and must check every requirement (and
   those of any document the request refers to, such as a subject) against
   the project, fixing what is missing. The turn ends only on
   `Answer: [verified] ...`, or after `CHAT_MAX_CHECKS` (3) checks, flagged
   as not verified. A question that only read files or searched the web ends
   at once, and example code is never run to demonstrate an explanation.
7. **Memory.** Once a turn ends it is compacted to (question, answer, tools used),
   so a long conversation does not drag old observations along. The oldest
   turns that no longer fit are summarized into a short recap the model
   keeps, instead of being forgotten.

Limits per turn (iterations, tokens, wall time) are in `schemas/tools/limits.py`
(`CHAT_*`).

## Tools

`mcp_tools_workspace.py` is an MCP server rooted at the project directory; every
path that resolves outside of it, symlinks included, is refused. Its tools run in
the server's process, never in the sandbox.

| Tool | Effect |
|------|--------|
| `list_files(directory, pattern)` | files matching a glob, recursively |
| `read_file(filepath, start_line, end_line)` | file with line numbers |
| `write_file(filepath, content)` | create or overwrite a file |
| `edit_file(filepath, old_str, new_str)` | replace one exact, unique string |
| `delete_file(filepath, recursive)` | delete a file or a directory (`recursive=True` for a non-empty one) |
| `search_code(pattern, file_pattern)` | regex search across the project |
| `get_diff()` | `git diff` of the uncommitted changes |
| `session_diff(filepath)` | diff of what friday itself changed since it started (new and deleted files included, works outside git) |
| `web_search(query)` | DuckDuckGo results: title, URL, snippet |
| `fetch_url(url)` | visible text of a web page |
| `read_image(filepath, question)` | an image of the project (screenshot, diagram, photo of a subject) read by a vision model: its text copied exactly, then what it shows; the first model of the `vision` role of the models file that answers (network only, unless that model is local) |
| `history(date, query)` / `history_read(conversation_id)` | the conversations saved by friday (all projects), read only: to come back to one by its day or its subject |
| `install_package(packages)` | pip install into friday's Python, after the user's approval (network only) |
| `run_code(language, code, stdin, args, flags, files, timeout)` | compile and run a C, C++, Rust, Go, Java, JavaScript, Python or Bash program in that language's own sandbox: a directory kept for the session (`reset=True` empties it), its own HOME and temporary directory, and its own CPU, file-size and (native code) memory limits; the build log, output, exit code or crash signal come back (not with `--restricted`, unless `--allow-shell`) |
| `run_command(command)` | any shell command in the project; the user approves each step that runs a command (`run_command`, `subprocess`, `os.system`), unless `--allow-shell` or `/commands off` |
| `diagnostics(filepath)` | errors and warnings of the file's checker: ruff/flake8, gcc/g++ `-fsyntax-only`, `cargo check`/rustc, `go vet`, javac, `node --check`, shellcheck/`bash -n`, JSON/TOML parsing. Run automatically after every step that edits files, its report appended to the Observation (`/diagnostics off` to stop) |

The sandbox can be tried without an LLM:

```bash
uv run sandbox                                                   # bare REPL
uv run sandbox --mcp-stdio "python mcp_tools_workspace.py --root ."
```

## Sandbox Design

`src/sandbox/` (`core.py`, `security.py`, `namespace.py`, `mcp_bridge.py`, `cli.py`)
implements `class Sandbox`, satisfying the shared `SandboxProtocol`:
`execute(code) -> ExecutionResult`, `get_manual() -> str`, `close()`.

**Isolation choice: a fresh `multiprocessing.Process` per `execute()` call**, not
in-process `exec()`. In-process execution makes a hard timeout and memory limit
hard to enforce cleanly (you can't reliably interrupt arbitrary running Python from
outside itself); a real OS process gives a real boundary — `SIGTERM` on timeout, a
hard `RLIMIT_AS`/`RLIMIT_NPROC`/`RLIMIT_NOFILE` via `resource.setrlimit` — at the
cost of having to carry state across calls explicitly. That state (the Python
namespace) is serialized with `dill` (handles closures/functions `pickle` can't)
and restored into the next process, which is how "variables persist between
`execute()` calls" is implemented despite each call being a brand-new process.

**Security layers, all stdlib-only** (no `RestrictedPython` or similar, as
required):
- **Imports** — `_restricted_import` (`security.py`) replaces `__import__` with an
  allowlist check (`SandboxConfig.authorized_imports`, supporting `"pkg.*"`
  wildcards), and strips unauthorized submodules pulled in via `from x import y`.
- **Filesystem** — `_restricted_open` wraps `open()`: normalizes `str`/`bytes`
  paths and resolves them with `os.path.realpath` *before* comparing them against
  `allowed_directories`, so a traversal like `<project>/../etc/passwd` can't escape
  the allowlist. In friday the only allowed directory is the project, which is
  also the worker's working directory.
- **Network** — allowed in friday (`SandboxConfig.allow_network`). With
  `--no-network`, `socket.socket` is replaced with a call that always raises, inside
  the worker process only, and the audit hook refuses the socket events.
- **Builtins** — the child's namespace only exposes an explicit allowlist of
  builtins (`namespace.py`); dangerous ones (`eval`, `exec`, `compile`, `open`,
  `__import__`, `input`, `breakpoint`, `globals`, `help`) are removed or
  overridden.
- **Attributes, checked at parse time** — the code is parsed with `ast` before
  anything runs and rejected if it touches a dunder attribute (the classic
  `().__class__.__bases__[0].__subclasses__()` route) or a frame/code attribute
  (`gi_frame`, `f_back`, `f_globals`, `f_builtins`, `tb_frame`, ...). Walking frames
  out of the `exec` frame is the other classic escape: it reaches the sandbox's own
  frames, whose builtins are the real, unrestricted ones.
- **Audit hook, the backstop** — the checks above work on names, but an authorized
  module can still hand out a dangerous one as a plain attribute (`typing.sys`, for
  instance, is the real `sys`). So right before the code runs, the worker installs a
  `sys.addaudithook` hook, which cannot be removed afterwards. It sees what the
  interpreter actually does, whatever object the code reached: every `open` (also
  `os.open`, `pathlib`) must stay inside `allowed_directories` (plus the Python
  install, so authorized modules can still be imported), and network
  (`socket.connect`/`bind`/`getaddrinfo`, unless the network is allowed), process spawning (`os.system`,
  `subprocess.Popen`, `os.exec*`, `os.posix_spawn`) and `ctypes` events are refused.
- **Timeout / memory** — enforced by the parent (`p.join(timeout=...)`, then
  `terminate()`/`kill()`) and by `resource.setrlimit(RLIMIT_AS, ...)` inside the
  child, respectively.
- **`KeyboardInterrupt`/`SystemExit`** — the worker only catches `Exception`, never
  these two. A real Ctrl+C reaches the parent directly (same process group): the
  current turn stops and the chat goes on. If generated code raises one itself, only the worker dies and the
  observation reports that the sandbox process died, so the model cannot shut the
  agent down.

**`final_answer(value)`** is injected into every sandbox namespace regardless of
which MCP server is connected — it is *not* an MCP tool. It works by raising an
internal `_FinalAnswer` exception that `execute()` catches and turns into
`ExecutionResult.final_answer`.

**MCP bridge** (`mcp_bridge.py`): the MCP client (`src/mcp_client.py`,
`src/mcp_sync_client.py`) and its event loop live in the **parent** process, never
in the sandboxed child — tool calls cross a `Queue` to a bridge thread in the
parent, which is why MCP tool actions are *not* subject to the sandbox's own
timeout (a tool like `run_command` can legitimately take longer than the code that
called it). Each request/response pair is tagged with a `generation_nb` so a
response arriving after its child was already killed on timeout can't be
misrouted into the next call. Every tool from the connected server becomes a
Python function in the sandbox namespace via `_make_tool_proxy`, with no tool name
ever hardcoded — connecting a different MCP server changes the available
functions and the generated manual (`get_manual()`) automatically.

## Resources

- [Sandbox design](https://www.youtube.com/watch?v=sL_syMmRkoU)
- [`multiprocessing`](https://docs.python.org/3/library/multiprocessing.html) —
  process isolation and IPC for the sandbox
- [`pickle`](https://docs.python.org/3/library/pickle.html) /
  [`dill`](https://pypi.org/project/dill/) — namespace persistence between
  `execute()` calls
- [Model Context Protocol](https://modelcontextprotocol.io/) — the protocol the
  sandbox speaks to the tool server

### Credits

friday is maintained by **mobenais**. The sandbox (`src/sandbox/`), the MCP
client and the first version of the tool server were written by **bclairot**
for Agent Smith, the two-person 42 project Friday is built on (its first
version, jarvis, started from that base).

### AI usage

AI coding assistants were used throughout the project; this section says
where, as honestly as possible.

- **Sandbox side (bclairot, 42 project).** An assistant explained concepts
  (MCP, an asyncio loop in a thread, `multiprocessing` IPC, Docker exec) from
  which the core of the sandbox, the MCP client and the tool servers were
  written by hand; it wrote the docstrings, reviewed the project against the
  subject and drafted the first README. Every change was reviewed and
  committed by bclairot.
- **Agent side (mobenais, 42 project).** An assistant reviewed and
  refactored code (extraction, shared CLI helpers, English naming, flake8),
  checked which free-tier models answer with real API calls, wrote the
  benchmark scripts and the simulations of provider failures, and drafted
  the benchmark report from the measured data.
- **Since then (mobenais).** Most of the code added after the 42 project
  was written by Claude Code (Anthropic's coding assistant), directed by
  mobenais: the voice (Piper, then XTTS with its warm-up bar, pauses,
  pronunciations, streaming and direct playback), `/talk` (microphone,
  Whisper, noise reduction, end-of-speech detection), the streamed answers,
  Friday's persona and the prompt-injection guard, the handling of
  explanation-only requests, the cleanup of the code comments, and
  DOCUMENTATION.md. mobenais chose each feature and its behavior, tested it
  on a real machine, reported what failed (Whisper mishearing the spoken
  "point", XTTS humming on short sentences, the voice too slow to start),
  and reviewed and committed every change.
