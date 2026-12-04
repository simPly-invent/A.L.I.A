"""Authorized models, debug flags and extraction of code from LLM answers."""

import ast
import json
import keyword
import os
import re
import shlex
from typing import Any, NamedTuple

from ..extracted_code import ExtractedCode
from .prompts import END_CODE

DEBUG_FALLBACK = os.environ.get("DEBUG_FALLBACK", "") not in ("", "0")
NO_FALLBACK = os.environ.get("NO_FALLBACK", "") not in ("", "0")

PYTHON_FENCE_LANGS = {
    "", "python", "py", "python3", "py3", "ipython", "tool_code"}
# Tool names some models (gpt-oss, ...) use for "run this Python code".
PYTHON_TOOL_NAMES = {"python", "ipython", "code", "execute", "run_python",
                     "execute_python", "code_interpreter"}
PYTHON_TOOL_ARGS = ("code", "script", "source", "input")
# Tool names for "run this shell command" (gpt-oss calls `exec` with
# cmd=["bash", "-lc", "ls"]): mapped to run_command, not Python's exec.
SHELL_TOOL_NAMES = {"exec", "bash", "shell", "sh", "terminal", "run_shell",
                    "shell_exec", "execute_command", "run_command"}
SHELL_TOOL_ARGS = ("command", "cmd", "commands", "script")
SHELLS = {"bash", "sh", "zsh"}
# A line where the model starts writing the sandbox's answer itself.
INVENTED_OBSERVATION = re.compile(
    r"^\s*(?:`{3,}\s*)?(?P<obs>Observation:)", re.M)
TOOL_CALL_MARKERS = ("<tool_call>", "<invoke", "<function", "Action Input:",
                     "```", "<py>", "<python>", "<tool_code>")
# Code wrapped in tags (<py>...</py>), the closing tag optional: stop
# sequences may cut it. Outside a fence, not <code>: prose quotes it.
TAGGED_CODE = re.compile(
    r"<(py|python|python3|code|tool_code)>\s*\n?(.*?)\s*(?:</\1>|$)", re.S)
TAGGED_CODE_ALONE = re.compile(
    r"<(py|python|python3|tool_code)>\s*\n?(.*?)\s*(?:</\1>|$)", re.S)
TAG_NOTE = ("Your code was wrapped in <{tag}> tags: they were removed. "
            "Write code in a ```py fence, without tags.")
RAW_ARGUMENTS = re.compile(
    r'"arguments"\s*:\s*(.*?)\s*\}?\s*(?:</tool_call>|$)', re.S)


def create_newcontext(current_context: str, original_prompt: str,
                      max_chars: int = 1200) -> str:
    """Build the handover note given to a model taking over the task."""
    tail = current_context[-max_chars:]
    if len(current_context) > max_chars:
        tail = "[...truncated...]\n" + tail
    return (
        "You are taking over from another assistant that was interrupted "
        "mid-task.\n"
        f"Original task: {original_prompt}\n"
        f"Last output it produced (possibly incomplete):\n{tail}\n"
        "Continue from there, in the same format. Do not restart from scratch "
        "and do not mention this handover.\n"
        "Write your answer to the user in the language of the original task "
        "above, even if the output before it is in another language."
    )


def fence_open(line: str) -> tuple[str, str] | None:
    """Return (fence, language) if `line` opens a code block, else None."""
    stripped = line.strip()
    char = stripped[:1]
    if char not in ("`", "~"):
        return None
    fence = char * (len(stripped) - len(stripped.lstrip(char)))
    if len(fence) < 3:
        return None
    words = stripped[len(fence):].split()
    return fence, (words[0].lower() if words else "")


def read_label(line: str, label: str) -> str | None:
    """Return the text after `label:` when the line starts with it."""
    head, colon, rest = line.partition(":")
    if colon and " ".join(head.split()) == label:
        return rest.strip()
    return None


def find_named_tag(text: str, tag: str, pos: int) -> tuple[str, int] | None:
    """Find the next <tag name="..."> from `pos`; return (name, end)."""
    while (start := text.find("<" + tag, pos)) != -1:
        pos = start + len(tag) + 1
        close = text.find(">", pos)
        if close == -1:
            return None
        attrs = text[pos:close]
        key, equal, value = attrs.partition("=")
        value = value.strip()
        if (attrs[:1].isspace() and key.strip() == "name" and equal
                and len(value) >= 2 and value[0] == value[-1] == '"'):
            return value[1:-1], close + 1
    return None


def python_tool_code(name: str, args: Any) -> str | None:
    """Code of a call to a generic "python" tool, or None."""
    if name.rsplit(".", 1)[-1] not in PYTHON_TOOL_NAMES:
        return None
    if isinstance(args, dict):
        args = next((args[key] for key in PYTHON_TOOL_ARGS if key in args),
                    None)
    return args if isinstance(args, str) and args.strip() else None


def shell_tool_code(name: str, args: Any) -> str | None:
    """A call to a generic shell tool as run_command(...), or None."""
    if name.rsplit(".", 1)[-1] not in SHELL_TOOL_NAMES:
        return None
    if isinstance(args, dict):
        args = next((args[key] for key in SHELL_TOOL_ARGS if key in args),
                    None)
    if isinstance(args, list) and all(isinstance(a, str) for a in args):
        if (len(args) >= 3 and args[0].rsplit("/", 1)[-1] in SHELLS
                and args[1] in ("-c", "-lc")):
            args = args[2]
        else:
            args = shlex.join(args)
    if not isinstance(args, str) or not args.strip():
        return None
    return f"result = run_command({args!r})\nprint(result)"


def looks_like_tool_call(text: str) -> bool:
    """True when `text` tries to call a tool or run code, even badly."""
    return any(marker in text for marker in TOOL_CALL_MARKERS)


def to_python_call(name: str, args: Any = None) -> str:
    """Turn a tool call into Python that prints its result."""
    code = python_tool_code(name, args)
    if code is None:
        code = shell_tool_code(name, args)
    if code is not None:
        return code
    name = name.rsplit(".", 1)[-1]
    if not name.isidentifier() or keyword.iskeyword(name):
        raise ValueError(f"invalid tool name: {name!r}")
    if args is None:
        parts: list[str] = []
    elif isinstance(args, dict):
        for key in args:
            if not str(key).isidentifier():
                raise ValueError(f"invalid argument name: {key!r}")
        parts = [f"{key}={value!r}" for key, value in args.items()]
    elif isinstance(args, list):
        parts = [repr(value) for value in args]
    else:
        parts = [repr(args)]
    return f"result = {name}({', '.join(parts)})\nprint(result)"


def xml_param_value(raw: str) -> Any:
    """Parse an XML parameter as JSON when possible, else keep the string."""
    stripped = raw.strip()
    if (stripped[:1] in "[{-0123456789"
            or stripped in ("true", "false", "null")):
        try:
            return json.loads(stripped)
        except ValueError:
            pass
    return raw.strip("\n")


def tool_call_from_json(obj: Any) -> tuple[str, Any] | None:
    """Return (name, arguments) of a JSON tool call, or None."""
    if not isinstance(obj, dict) or not isinstance(obj.get("name"), str):
        return None
    args = obj.get("arguments", obj.get("parameters"))
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            pass
    return obj["name"], args


def echo_last_expression(code: str) -> str:
    """`code` printing the value of its last line when that line is a bare
    expression, as a Python prompt does: `read_file("a.py")` alone printed
    nothing, and weak models then took the file as read."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code
    if not tree.body or not isinstance(tree.body[-1], ast.Expr):
        return code
    value = tree.body[-1].value
    if (isinstance(value, ast.Call) and isinstance(value.func, ast.Name)
            and value.func.id in ("print", "final_answer")):
        return code
    tree.body[-1:] = ast.parse(
        "_ = None\nif _ is not None:\n    print(_)").body
    assign = tree.body[-2]
    assert isinstance(assign, ast.Assign)
    assign.value = value
    return ast.unparse(ast.fix_missing_locations(tree))


def is_valid_python(code: str) -> bool:
    try:
        ast.parse(code)
    except SyntaxError:
        return False
    return True


class Block(NamedTuple):
    """One fenced block found in an answer, and how it was delimited."""

    lang: str
    code: str
    closed: bool
    skipped_fence: bool = False


def split_blocks(text: str) -> list[Block]:
    """Return every fenced block found in `text`."""
    blocks = []
    lines = text.splitlines(keepends=True)
    i = 0
    while i < len(lines):
        opening = fence_open(lines[i])
        if opening is None:
            i += 1
            continue
        fence, lang = opening
        start = i + 1
        # A line starting with the fence closes the block even with text
        # after it ("```Observation:"): it is never valid code anyway.
        ends = [j for j in range(start, len(lines))
                if lines[j].lstrip().startswith(fence)
                and lines[j].lstrip()[len(fence):len(fence) + 1]
                != fence[0]]
        if not ends:
            blocks.append(Block(lang, "".join(lines[start:]), False))
            break
        end = ends[0]
        if lang in PYTHON_FENCE_LANGS:
            end = next((j for j in ends
                        if is_valid_python("".join(lines[start:j]))), end)
        blocks.append(Block(lang, "".join(lines[start:end]), True,
                            skipped_fence=end != ends[0]))
        i = end + 1
    return blocks


def repair_notes(block: Block, total: int,
                 joined: bool = False) -> list[str]:
    """Explain every liberty taken to read `block` as Python; `joined`
    when the `total` blocks were run together."""
    notes = []
    if not block.closed:
        notes.append("Your code block was not closed; everything after "
                     "the opening fence was run as Python.")
    if not block.lang:
        notes.append("Your code fence carried no language tag; its content "
                     "was run as Python. Open it with ```py.")
    if block.skipped_fence:
        notes.append("A ``` inside your code block was read as part of the "
                     "code, not as its end.")
    if total > 1 and joined:
        notes.append(f"Your answer held {total} code blocks; they were run "
                     "in order, as one step. Send exactly one block per "
                     "step.")
    elif total > 1:
        notes.append(f"Your answer held {total} code blocks; only the last "
                     "one was run. Send exactly one block per step.")
    return notes


def extract_python_block(text: str) -> ExtractedCode | None:
    """Last Python block, an unclosed one, or a ```json tool call."""
    blocks = split_blocks(text)
    python = [block for block in blocks
              if block.lang in PYTHON_FENCE_LANGS and block.code.strip()]
    if python:
        block = python[-1]
        code = block.code.strip("\n")
        # Small models split one step into blocks (write, then run): they
        # run in order, unless one repeats another or they do not parse
        # together (a corrected copy, a fragment).
        codes = [b.code.strip("\n") for b in python]
        joined = "\n".join(codes)
        together = (len(codes) > 1 and len(set(codes)) == len(codes)
                    and not any(TAGGED_CODE.fullmatch(c.strip())
                                for c in codes)
                    and is_valid_python(joined))
        if together:
            code = joined
        notes = repair_notes(block, len(python), together)
        tagged = TAGGED_CODE.fullmatch(code.strip())
        if tagged is not None:
            code = tagged.group(2)
            notes.append(TAG_NOTE.format(tag=tagged.group(1)))
        return ExtractedCode(code=code, format="python",
                             note=" ".join(notes) or None)

    for lang, code, *_ in reversed(blocks):
        if lang != "json":
            continue
        try:
            call = tool_call_from_json(json.loads(code))
        except ValueError:
            call = None
        if call is None:
            continue
        try:
            return ExtractedCode(
                code=to_python_call(*call), format="hermes",
                note="Your ```json block was read as a tool call and "
                     "converted to a Python call.")
        except ValueError:
            pass
    return None


def extract_xml_call(text: str) -> ExtractedCode | None:
    """Convert every <invoke name=...> XML tool call to Python."""
    calls = []
    pos = 0
    while (invoke := find_named_tag(text, "invoke", pos)) is not None:
        name, body_start = invoke
        body_end = text.find("</invoke>", body_start)
        if body_end == -1:
            body_end = len(text)
        body = text[body_start:body_end]
        pos = body_end + len("</invoke>")

        args = {}
        param_pos = 0
        while (param := find_named_tag(body, "parameter",
                                       param_pos)) is not None:
            param_name, value_start = param
            value_end = body.find("</parameter>", value_start)
            if value_end == -1:
                break
            args[param_name] = xml_param_value(body[value_start:value_end])
            param_pos = value_end + len("</parameter>")
        try:
            calls.append(to_python_call(name, args))
        except ValueError:
            return None
    if not calls:
        return None
    return ExtractedCode(code="\n".join(calls), format="xml",
                         note="Your XML <invoke> tool call was converted to "
                              "a Python call.")


def extract_hermes_call(text: str) -> ExtractedCode | None:
    """Convert every <tool_call>{json}</tool_call> to Python."""
    decoder = json.JSONDecoder()
    calls = []
    pos = 0
    while (start := text.find("<tool_call>", pos)) != -1:
        pos = start + len("<tool_call>")
        json_start = len(text) - len(text[pos:].lstrip())
        try:
            obj, _ = decoder.raw_decode(text, json_start)
        except ValueError:
            raw = RAW_ARGUMENTS.search(text, pos)
            if raw and is_valid_python(raw.group(1)):
                calls.append(raw.group(1))
            continue
        call = tool_call_from_json(obj)
        if call is None:
            continue
        try:
            calls.append(to_python_call(*call))
        except ValueError:
            return None
    if not calls:
        return None
    return ExtractedCode(code="\n".join(calls), format="hermes",
                         note="Your <tool_call> JSON was converted to a "
                              "Python call.")


def extract_react_call(text: str) -> ExtractedCode | None:
    """Convert the last ReAct Action / Action Input pair to Python."""
    lines = text.splitlines()
    found = None
    for i in range(len(lines) - 1):
        name = read_label(lines[i], "Action")
        first = read_label(lines[i + 1], "Action Input")
        if (not name or first is None
                or not name.replace(".", "_").isidentifier()):
            continue
        body = [first]
        for line in lines[i + 2:]:
            if any(read_label(line, label) is not None
                   for label in ("Observation", "Thought", "Action")):
                break
            body.append(line)
        found = (name, "\n".join(body))
    if found is None:
        return None
    name, raw = found
    raw = raw.strip()
    if raw.startswith("```"):
        raw = raw.strip("`").removeprefix("json").strip()
    try:
        args = json.loads(raw) if raw else None
    except ValueError:
        args = raw
    try:
        code = to_python_call(name, args)
    except ValueError:
        return None
    return ExtractedCode(code=code, format="react",
                         note="Your ReAct Action / Action Input was "
                              "converted to a Python call.")


def extract_tagged_code(text: str) -> ExtractedCode | None:
    """Python between code tags (<py>...</py>), outside any fence."""
    found = list(TAGGED_CODE_ALONE.finditer(text))
    if not found or not is_valid_python(found[-1].group(2)):
        return None
    tag, code = found[-1].groups()
    return ExtractedCode(code=code.strip("\n"), format="python",
                         note=TAG_NOTE.format(tag=tag))


def extract_unfenced_code(text: str) -> ExtractedCode | None:
    """Python written after a bare `Code:` line, if it parses."""
    lines = text.splitlines(keepends=True)
    label = next((i for i, line in enumerate(lines)
                  if read_label(line, "Code") == ""), None)
    if label is None:
        return None
    code = "".join(lines[label + 1:]).strip("\n")
    if not code.strip() or not is_valid_python(code):
        return None
    return ExtractedCode(code=code, format="python",
                         note="No code fence found; the text after 'Code:' "
                              "was run as Python. Wrap your code in "
                              "```py ... ```.")


def extract_code(text: str) -> ExtractedCode | None:
    """Extract the code to run from an LLM answer, whatever its format."""
    text = text.replace(END_CODE, "")
    # Whatever follows an Observation the model wrote itself is invented.
    invented = INVENTED_OBSERVATION.search(text)
    if invented is not None:
        text = text[:invented.start("obs")]
    for extractor in (extract_python_block, extract_xml_call,
                      extract_hermes_call, extract_react_call,
                      extract_tagged_code, extract_unfenced_code):
        extracted = extractor(text)
        if extracted is not None:
            return extracted
    return None
