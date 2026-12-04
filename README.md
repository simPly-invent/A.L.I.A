# Friday

*By mobenais. Built on Agent Smith, a 42 project: jarvis, Friday's first
version, started from its base, then came Alia (A.L.I.A, Assistante
Logicielle Intelligente et Attentive), and Friday has since grown well
beyond it.*

Friday is a coding assistant for the terminal, with a voice. Start it in any
directory and talk to it, typed or out loud: it reads, searches and edits the
files of that directory, runs commands and programs, looks things up on the
web, and answers aloud in French. Every step it takes is Python code run in a
sandbox.

She speaks of herself in the feminine, calls you "monsieur", and is calm,
precise, heavily sarcastic and brutally frank: no flattery, and a bad idea is
called one before it is fixed.

How every part works, pipeline by pipeline: [DOCUMENTATION.md](DOCUMENTATION.md).

- [Install](#install)
- [Quick start](#quick-start)
- [Talking to Friday](#talking-to-friday)
- [Commands](#commands)
- [Models](#models)
- [How a turn works](#how-a-turn-works)
- [Tools](#tools)
- [Sandbox](#sandbox)
- [Credits](#credits)

## Install

One line, which also updates an existing install:

```bash
curl -fsSL https://raw.githubusercontent.com/simPly-invent/friday/main/install.sh | sh
```

Or from a clone:

```bash
git clone https://github.com/simPly-invent/friday.git && cd friday
make install        # uv sync, asks for the API keys, adds the `friday` alias
make local          # optional: Ollama and the local models of models.json (~8 GB)
make voice          # optional: the voices and Whisper, downloaded ahead of time
source ~/.zshrc
```

| Target | Effect |
|--------|--------|
| `make keys` | (re)enter the API keys, stored in `.env` (chmod 600). Several keys of one provider go on one line, comma-separated: on a 429 the next one is used |
| `make alias` | add or update the `friday` alias in `~/.zshrc` |
| `make voice` | download the voices reading the answers and Whisper for `/talk` (~600 MB, ~2 GB more for XTTS on Apple Silicon) |
| `make vscode` | install the VS Code extension (`vscode/`) |
| `sh uninstall.sh` | remove the command and the alias; asks before removing the install, history, voices and models (`--yes`: all) |

macOS on Apple Silicon gets the most out of it (Whisper and XTTS on the GPU);
Linux works, with the CPU voices.

## Quick start

```bash
cd ~/some/project
friday                          # agent on the current directory
friday --root path/to/project   # on another directory
```

| Option | Effect |
|--------|--------|
| `--model-name <model>` | start on this model (see `/models`) |
| `--adaptive` | Claude chosen per task: haiku, sonnet or opus |
| `--intense` | big projects: a checked plan, no step or time limit |
| `--allow-shell` | run system commands without asking first |
| `--confirm` | ask before every step |
| `--no-network` | no internet, no web tools |
| `--no-tools` | plain chat, no file access |
| `--restricted` | no `run_code` sandboxes |
| `--no-voice` | do not read the answers aloud |
| `--tts <engine>` | voice engine: `kokoro`, `piper`, `xtts`, `pocket`, `supertonic` |
| `--plain` | line-based interface instead of the full-screen one |

From the repository, `make chat` runs Friday on the repository itself. A line
ending with `\` continues on the next one.

## Talking to Friday

**The voice.** Every final answer is read aloud, code left out, and written
word by word as it is said. The default voice is Kokoro-82M's French "siwis"
(about 330 MB, Apache 2.0): natural, light, it starts at once. Others, with
`--tts` or `/voice <engine>`:

| Engine | Voice |
|--------|-------|
| `kokoro` | default: natural and light |
| `piper` | Piper's French "pierre": the fastest, where Kokoro is not installed |
| `xtts` | XTTS-v2 on the GPU (Apple Silicon, about 2 GB, non-commercial CPML license): the most natural, warms up for about a minute |
| `pocket`, `supertonic` | Pocket TTS and Supertonic, to compare with Kokoro; downloaded on first use |

Without any of them, `say` on macOS (Thomas, or `FRIDAY_VOICE`), `espeak`
elsewhere. English technical words are respelled so a French voice says them
right (`src/pronunciations.json`).

**`/talk` (Ctrl+T)** turns the session into a conversation:

- What you say is cleaned of background noise and transcribed locally by
  Whisper (on the GPU on Apple Silicon). The message is sent when you stay
  silent for about a second, sooner after a finished sentence, or at once if
  it ends with "point".
- A message still unanswered after 1.2 s gets a short spoken reply written
  for it ("Ah, le micro encore ?"), and a general question goes to a quicker
  model.
- Speak over Friday to cut her off: she stops, remembers what you heard of
  her answer, and answers what you say instead. "Stop" or "attends" only
  silence her; `FRIDAY_BARGE=off` turns this off.
- **`/ptt`** switches to push-to-talk: only what you say while Space is held
  counts, sent when you let go. A tap opens the microphone and a second tap
  sends. `FRIDAY_PTT=on` makes it the default.
- "Au revoir Friday" (or "fin de l'écoute") ends it. macOS asks once for the
  terminal's microphone permission.

## Commands

**Session**

| Command | Effect |
|---------|--------|
| `/new` | new session |
| `/history [word]` | past conversations, newest first, or those containing a word (saved in `~/.local/share/friday/history/`) |
| `/resume n` | take back conversation `n` of `/history`, with its context |
| `/undo` | put back the files the last turn wrote, edited or deleted; repeat it to go further back. A file changed since is left alone |
| `/diff [path]` | colored diff of what Friday changed since launch |
| `/watch [on\|off]` | mentor mode: comments your own edits as you make them |
| `/help`, `/exit` | the command list; quit (or Ctrl+D) |

**How Friday works**

| Command | Effect |
|---------|--------|
| `/agent`, `/chat` | agent mode, which reads and edits files (default), or plain conversation without tools (Tab switches) |
| `/intense [on\|off]` | big projects: a checklist kept and checked, no step or time limit |
| `/adaptive [on\|off]` | Claude chosen per task: haiku, sonnet or opus |
| `/check [on\|off]` | verify the result against the request before finishing (default on) |
| `/rewrite [on\|off]` | rephrase each short message before sending it |
| `/confirm [on\|off]` | ask before every step |
| `/commands [on\|off]` | ask before each step that runs a system command (default on, off with `--allow-shell`) |
| `/allow [command]`, `/disallow command` | list, add or remove the commands that never ask (`~/.config/friday/allowed_commands`). Answer `t` in an approval to always allow its commands |
| `/diagnostics [on\|off]` | append the compiler/linter report to each step that edits files (default on) |

**Voice**

| Command | Effect |
|---------|--------|
| `/voice [on\|off\|<engine>]` | toggle the voice, or switch engine and turn it on |
| `/tts` | choose the voice engine in a list |
| `/talk [on\|off]` | voice conversation (Ctrl+T) |
| `/ptt [on\|off]` | push-to-talk for `/talk` |

**Models and usage**

| Command | Effect |
|---------|--------|
| `/models` | choose the model in a list |
| `/model_name` | the model in use |
| `/keys` | API key rotation per provider |
| `/tokens` | tokens used and history size |
| `/bench` | 429s per model, and how many models can still answer |
| `/latence` | for the last turns, seconds from your message to the first word, the first sound and the end |

## Models

Friday runs **fully locally** by default: the models of `models.json` are
served by Ollama on this machine (`make local`), with no key and no network.
On 8 GB of memory they are 3-4B models, slower and weaker than hosted ones.
`FRIDAY_MODELS=remote` uses the hosted providers of `models.remote.json`
instead (Groq, Gemini, Mistral, keys from `make keys`), and Claude can be
used through a Claude subscription (`claude-code:*` models). Each model has
roles (agent, fast, voice, vision, transcript...) and a task goes to the
first model of its role that answers.

## How a turn works

Each message starts a Thought → Code → Observation loop (`src/chat_session.py`
on top of `src/agent_loop.py`) that ends when the model writes `Answer:`.

1. **Prompt.** Friday's persona and rules (`schemas/tools/prompts.py`), then
   the sandbox manual, generated from the connected MCP server: the tool list
   is never hardcoded.
2. **Call.** `make_llm(model)` (`llm/registry.py`) builds the client for the
   model's provider. Generation stops on `<end_code>`, so the model cannot
   invent an observation.
3. **Extraction.** `extract_code` (`schemas/tools/tools_agent.py`) accepts a
   Python block and several other tool-call formats, converted into Python;
   every liberty taken is reported back to the model.
4. **Execution.** The code runs in the sandbox; stdout, stderr, errors,
   timeouts and truncation become the next observation.
5. **Provider failures.** On a 429 the provider's next key is used; when a
   provider is exhausted, the next model of the models file takes over with a
   handover note. A 413 shrinks the history.
6. **Verification.** When the turn changed the project or ran something, the
   answer must check every requirement of the request (and of any document
   it refers to) against the project, and fix what is missing. It ends on
   `Answer: [verified] ...`, or after 3 checks, flagged as not verified.
7. **Memory.** A finished turn is compacted to its question, answer and
   tools used; the oldest turns that no longer fit become a short recap.

Limits per turn (iterations, tokens, wall time) are in
`schemas/tools/limits.py`.

## Tools

`mcp_tools_workspace.py` is an MCP server rooted at the project directory:
every path that resolves outside of it, symlinks included, is refused. Its
tools run in the server's process, never in the sandbox.

| Tool | Effect |
|------|--------|
| `list_files`, `read_file`, `search_code` | find, read (with line numbers) and regex-search the project's files |
| `write_file`, `edit_file`, `delete_file` | create or overwrite, replace one exact unique string, delete |
| `get_diff`, `session_diff` | `git diff` of the uncommitted changes; diff of what Friday changed since it started (works outside git) |
| `run_command` | any shell command in the project, approved by the user unless `--allow-shell` or `/commands off` |
| `run_code` | compile and run C, C++, Rust, Go, Java, JavaScript, Python or Bash in that language's own sandbox, with its own HOME and CPU, file-size and memory limits |
| `diagnostics` | the file's checker (ruff, gcc, cargo check, go vet, javac, node, shellcheck...), also run after every edit |
| `web_search`, `fetch_url` | DuckDuckGo results; the visible text of a page |
| `read_image` | an image of the project read by a vision model: its text, then what it shows |
| `history`, `history_read` | Friday's saved conversations, by day or subject |
| `install_package` | pip install into Friday's Python, after approval |

The sandbox can be tried without a model:

```bash
uv run sandbox                                                   # bare REPL
uv run sandbox --mcp-stdio "python mcp_tools_workspace.py --root ."
```

## Sandbox

`src/sandbox/` implements `Sandbox` (`execute(code) -> ExecutionResult`,
`get_manual()`, `close()`).

**A fresh `multiprocessing.Process` per `execute()`**, not in-process
`exec()`: a real OS process gives a real boundary (`SIGTERM` on timeout,
`RLIMIT_AS`/`RLIMIT_NPROC`/`RLIMIT_NOFILE`). Variables persist between calls
because the namespace is serialized with `dill` and restored into the next
process.

**Security layers, stdlib only:**

- **Imports**: `__import__` is replaced with an allowlist check (`"pkg.*"`
  wildcards), submodules pulled in by `from x import y` included.
- **Filesystem**: `open()` resolves paths with `os.path.realpath` before
  comparing them to the allowed directories (in Friday, only the project), so
  `../` cannot escape.
- **Network**: allowed in Friday; with `--no-network`, `socket.socket` always
  raises in the worker, and the audit hook refuses socket events.
- **Builtins**: only an explicit allowlist (`eval`, `exec`, `compile`,
  `open`, `__import__`, `globals`... removed or overridden).
- **Attributes, at parse time**: code touching a dunder attribute or a frame
  attribute (`f_back`, `f_globals`, `tb_frame`...) is rejected before it runs,
  closing the classic `__subclasses__()` and frame-walking escapes.
- **Audit hook, the backstop**: a `sys.addaudithook` hook, which cannot be
  removed, sees what the interpreter really does, whatever object the code
  reached (`typing.sys` is the real `sys`): every `open` stays inside the
  allowed directories, and network, process spawning and `ctypes` are
  refused.
- **Timeout and memory**: enforced by the parent (`join`, then
  `terminate`/`kill`) and by `setrlimit` in the child.
- **`KeyboardInterrupt`/`SystemExit`** raised by generated code only kill the
  worker; a real Ctrl+C stops the turn, not the chat.

`final_answer(value)` is injected into every namespace (not an MCP tool): it
raises an internal exception that `execute()` turns into the final answer.

**MCP bridge** (`mcp_bridge.py`): the MCP client and its event loop live in
the parent, never in the sandboxed child; tool calls cross a `Queue` to a
bridge thread, so a long tool such as `run_command` is not bound by the
sandbox timeout. Each request is tagged with a generation number, so a
response arriving after its child was killed is never misrouted. Every tool
of the connected server becomes a Python function in the namespace, and the
manual follows: another MCP server changes both automatically.

Resources: [sandbox design](https://www.youtube.com/watch?v=sL_syMmRkoU),
[`multiprocessing`](https://docs.python.org/3/library/multiprocessing.html),
[`dill`](https://pypi.org/project/dill/),
[Model Context Protocol](https://modelcontextprotocol.io/).

## Credits

Friday is maintained by **mobenais**. The sandbox (`src/sandbox/`), the MCP
client and the first version of the tool server were written by **bclairot**
for Agent Smith, the two-person 42 project Friday is built on.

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
- **Since then (mobenais).** Most of the code added after the 42 project was
  written by Claude Code (Anthropic's coding assistant), directed by
  mobenais: the voices (Piper, XTTS, Kokoro, pronunciations, streaming and
  direct playback), `/talk` (microphone, Whisper, noise reduction,
  end-of-speech detection, cutting Friday off, push-to-talk), the streamed
  answers, Friday's persona and the prompt-injection guard, the VS Code
  extension, and DOCUMENTATION.md. mobenais chose each feature and its
  behavior, tested it on a real machine, reported what failed, and reviewed
  and committed every change.
