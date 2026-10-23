"""Reading tools called directly, without the sandbox process.

A turn that only reads (a check, a search, an explanation) runs no code:
its steps may only call reading tools with literal arguments, and the
parent calls them on the MCP server itself, with no worker process. The
accepted steps are plain sequences of

    print(read_file("main.py"))
    page = fetch_url("https://...")
    print(page)
    search_code("XTTS_RATE")          # a bare call is printed too

Anything else (a loop, an f-string, arithmetic, an unknown name) is not
run at all: `read_directly` returns None, and the step is sent back.
"""

from __future__ import annotations

import ast
import time
from collections.abc import Callable
from typing import Any

from schemas import ExecutionResult, SandboxConfig

# One planned statement: ("call", target name or None, tool, kwargs, echo)
# or ("print", names and literal values to print).
Plan = list[tuple[Any, ...]]


class SandboxDirectMixin:
    """Runs a step made only of reading-tool calls, in this process."""

    config: SandboxConfig
    _tool_param_names: dict[str, list[str]]
    # From SandboxMCPBridgeMixin: one call on the MCP server.
    _execute_mcp_call: Callable[[str, str, dict[str, Any]], tuple[bool, Any]]

    def read_directly(self, code: str,
                      tools: frozenset[str]) -> ExecutionResult | None:
        """Run `code` without the sandbox when it only calls `tools` with
        literal arguments; None when it does anything else (nothing ran).
        """
        plan = self._plan(code, tools)
        if plan is None:
            return None
        start = time.monotonic()
        values: dict[str, Any] = {}
        printed: list[str] = []
        error = None
        for step in plan:
            if step[0] == "print":
                printed.append(" ".join(
                    str(values[item[1]]) if item[0] == "name" else str(item[1])
                    for item in step[1]))
                continue
            _, target, name, kwargs, echo = step
            try:
                success, payload = self._execute_mcp_call(
                    "use_tool", name, kwargs)
            except Exception as e:  # noqa: BLE001  (shown to the model)
                success, payload = False, str(e)
            if not success:
                error = f"Error: Tool '{name}' execution failed: {payload}"
                break
            if target is not None:
                values[target] = payload
            if echo and payload is not None:
                printed.append(str(payload))
        stdout = "\n".join(printed) + ("\n" if printed else "")
        limit = self.config.max_output_length
        return ExecutionResult(
            stdout=stdout[:limit], error=error,
            truncated=len(stdout) > limit,
            duration_ms=(time.monotonic() - start) * 1000)

    def _plan(self, code: str, tools: frozenset[str]) -> Plan | None:
        """The statements of `code` as tool calls and prints, checked
        whole before anything runs; None if one is not allowed."""
        try:
            tree = ast.parse(code)
        except SyntaxError:
            return None
        plan: Plan = []
        assigned: set[str] = set()
        for node in tree.body:
            if (isinstance(node, ast.Assign) and len(node.targets) == 1
                    and isinstance(node.targets[0], ast.Name)):
                call = self._tool_call(node.value, tools)
                if call is None:
                    return None
                assigned.add(node.targets[0].id)
                plan.append(("call", node.targets[0].id, *call, False))
                continue
            if not isinstance(node, ast.Expr):
                return None
            value = node.value
            if (isinstance(value, ast.Call)
                    and isinstance(value.func, ast.Name)
                    and value.func.id == "print" and not value.keywords):
                items: list[tuple[str, Any]] = []
                for arg in value.args:
                    call = self._tool_call(arg, tools)
                    if call is not None:
                        name = f"_{len(plan)}"
                        plan.append(("call", name, *call, False))
                        items.append(("name", name))
                    elif isinstance(arg, ast.Name) and arg.id in assigned:
                        items.append(("name", arg.id))
                    elif isinstance(arg, ast.Constant):
                        items.append(("value", arg.value))
                    else:
                        return None
                plan.append(("print", items))
                continue
            call = self._tool_call(value, tools)
            if call is None:
                return None
            plan.append(("call", None, *call, True))
        return plan

    def _tool_call(self, node: ast.expr,
                   tools: frozenset[str]) -> tuple[str, dict] | None:
        """(tool, keyword arguments) when `node` calls one of `tools`
        with literal arguments only."""
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in tools):
            return None
        params = self._tool_param_names.get(node.func.id, [])
        if len(node.args) > len(params):
            return None
        kwargs: dict[str, Any] = {}
        try:
            for param, arg in zip(params, node.args):
                kwargs[param] = ast.literal_eval(arg)
            for keyword in node.keywords:
                if keyword.arg is None or keyword.arg in kwargs:
                    return None
                kwargs[keyword.arg] = ast.literal_eval(keyword.value)
        except ValueError:
            return None
        return node.func.id, kwargs
