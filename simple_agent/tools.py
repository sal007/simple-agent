"""Tools: plain Python functions the model is allowed to call.

A tool is registered with the @tool decorator, which records its name,
description and a JSON Schema for its arguments. The agent sends those
descriptions to the model; when the model asks for a tool, the registry
runs the function and returns its result as text.

Tools that change things (writing files, running commands) are registered
with confirm=True. Before running one, the registry asks the `approve`
callback, which the CLI wires to a y/N prompt. Nothing runs without a yes.

Adding a tool is the easiest way to extend the agent. Copy one below.
"""

from __future__ import annotations

import ast
import datetime as _dt
import operator
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .providers.base import ToolSpec


@dataclass
class Tool:
    spec: ToolSpec
    func: Callable[..., Any]
    confirm: bool = False  # Ask the user before every call.
    # Runs with the same arguments before the user is asked; raising refuses
    # the call (the sandbox uses it, so you're never asked about a call it
    # would refuse anyway).
    check: Callable[..., Any] | None = None


# Given a tool name and its arguments, return True to allow the call.
Approver = Callable[[str, dict[str, Any]], bool]


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}
        # Who decides whether a confirm=True tool may run. With no approver
        # (e.g. in tests or scripts), those tools are always declined.
        self.approve: Approver | None = None

    def tool(self, description: str, parameters: dict[str, Any] | None = None, confirm: bool = False):
        """Decorator: register `func` as a tool the model can call.

        `parameters` is a JSON Schema object describing the keyword arguments.
        `confirm=True` means the user must approve each call.
        """

        def register(func: Callable[..., Any]) -> Callable[..., Any]:
            schema = parameters or {"type": "object", "properties": {}}
            self.add(ToolSpec(func.__name__, description, schema), func, confirm)
            return func

        return register

    def add(self, spec: ToolSpec, func: Callable[..., Any], confirm: bool = False) -> None:
        """Register a tool without the decorator (mcp.py uses this for server tools)."""
        self._tools[spec.name] = Tool(spec, func, confirm)

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def remove(self, name: str) -> None:
        self._tools.pop(name, None)

    def update(self, other: ToolRegistry) -> None:
        """Add all of another registry's tools, replacing any with the same name."""
        self._tools.update(other._tools)

    def copy(self) -> ToolRegistry:
        """A new registry with the same tools, to add more to without changing this one."""
        new = ToolRegistry()
        new._tools = dict(self._tools)
        new.approve = self.approve
        return new

    def asks_first(self, name: str) -> bool:
        return name in self._tools and self._tools[name].confirm

    def specs(self) -> list[ToolSpec]:
        return [t.spec for t in self._tools.values()]

    def names(self) -> list[str]:
        return list(self._tools)

    def run(self, name: str, arguments: dict[str, Any]) -> str:
        """Run a tool and always return a string, even on failure.

        Errors are returned to the model as text rather than raised, so the
        model can see what went wrong and try again.
        """
        tool = self._tools.get(name)
        if tool is None:
            return f"Error: unknown tool {name!r}. Available tools: {', '.join(self._tools)}"
        if "__invalid_json__" in arguments:
            return f"Error: arguments were not valid JSON: {arguments['__invalid_json__']}"
        # Parameters starting with _ are set by the agent itself (e.g. the sandbox), never by the model.
        arguments = {k: v for k, v in arguments.items() if not k.startswith("_")}
        if tool.check:
            try:
                tool.check(**arguments)
            except Exception as exc:  # noqa: BLE001
                return f"Error: {exc}"
        if tool.confirm and not (self.approve and self.approve(name, arguments)):
            return "The user declined this tool call. Don't retry it; ask the user what they would like instead."
        try:
            return str(tool.func(**arguments))
        except Exception as exc:  # noqa: BLE001 - any failure goes back to the model
            return f"Error: {type(exc).__name__}: {exc}"


# The default set of tools. Most only read; write_file, edit_file and
# run_shell change things, so they ask first.
default_tools = ToolRegistry()


@default_tools.tool("Get the current local date and time.")
def get_current_time() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


@default_tools.tool(
    "Evaluate an arithmetic expression, e.g. '(2 + 3) * 4 ** 2 / 7'. "
    "Supports + - * / // % ** and parentheses.",
    {
        "type": "object",
        "properties": {"expression": {"type": "string", "description": "The expression to evaluate."}},
        "required": ["expression"],
    },
)
def calculator(expression: str) -> str:
    return str(_safe_eval(ast.parse(expression, mode="eval").body))


@default_tools.tool(
    "List the files and folders in a directory.",
    {
        "type": "object",
        "properties": {"path": {"type": "string", "description": "Directory path. Defaults to '.'."}},
    },
)
def list_files(path: str = ".") -> str:
    entries = sorted(Path(path).iterdir())
    lines = [f"{p.name}/" if p.is_dir() else p.name for p in entries]
    return "\n".join(lines) or "(empty directory)"


@default_tools.tool(
    "Read a text file and return its contents (truncated to max_chars).",
    {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Path to the file."},
            "max_chars": {"type": "integer", "description": "Maximum characters to return. Defaults to 10000."},
        },
        "required": ["path"],
    },
)
def read_file(path: str, max_chars: int = 10_000) -> str:
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    if len(text) > max_chars:
        return text[:max_chars] + f"\n... [truncated, {len(text) - max_chars} more characters]"
    return text


@default_tools.tool(
    "Write text to a file, creating it (and any missing folders) or replacing its contents.",
    {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Path to the file."},
            "content": {"type": "string", "description": "The full text to write."},
        },
        "required": ["path", "content"],
    },
    confirm=True,
)
def write_file(path: str, content: str) -> str:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return f"Wrote {len(content)} characters to {target}"


@default_tools.tool(
    "Change part of a text file: replace old_text with new_text. old_text must match the file exactly "
    "(spaces and indentation too) and appear once; include a few surrounding lines to make it unique, or "
    "set replace_all to change every occurrence. Read the file first. Use write_file for new files.",
    {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Path to the file."},
            "old_text": {"type": "string", "description": "The exact text to replace."},
            "new_text": {"type": "string", "description": "The text to put in its place (can be empty)."},
            "replace_all": {"type": "boolean", "description": "Replace every occurrence. Defaults to false."},
        },
        "required": ["path", "old_text", "new_text"],
    },
    confirm=True,
)
def edit_file(path: str, old_text: str, new_text: str, replace_all: bool = False) -> str:
    target = Path(path)
    with open(target, encoding="utf-8", newline="") as f:  # newline="": keep \r\n line endings as they are.
        text = f.read()
    if not old_text:
        return "Error: old_text is empty. To create a file or replace all of it, use write_file."
    if "\r\n" in text and "\r\n" not in old_text:  # A Windows-style file; the model writes plain \n.
        old_text, new_text = old_text.replace("\n", "\r\n"), new_text.replace("\n", "\r\n")
    count = text.count(old_text)
    if count == 0:
        return (f"Error: old_text was not found in {path}. It must match exactly, including spaces and "
                "indentation; read the file again and copy the text.")
    if count > 1 and not replace_all:
        lines = [text.count("\n", 0, m.start()) + 1 for m in re.finditer(re.escape(old_text), text)]
        return (f"Error: old_text appears {count} times in {path} (lines {', '.join(map(str, lines[:10]))}). "
                "Include more surrounding lines so it matches once, or set replace_all to true.")
    first_line = text.count("\n", 0, text.index(old_text)) + 1
    with open(target, "w", encoding="utf-8", newline="") as f:
        f.write(text.replace(old_text, new_text))
    return f"Edited {path}: replaced {count} occurrence{'s' if count > 1 else ''}, starting at line {first_line}."


# Folders that are never searched: tools' caches and installed packages, not your files.
SKIPPED_DIRS = {".git", ".hg", ".svn", ".venv", "venv", "node_modules", "__pycache__", ".mypy_cache",
                ".pytest_cache", ".ruff_cache", ".tox", ".idea", ".vscode", "dist", "build"}


@default_tools.tool(
    "Search the contents of text files for a regular expression and return matching lines as "
    "'path:line: text'. Searches every file under path (skipping .git, .venv, node_modules and the like), "
    "or only files matching glob (e.g. '*.py').",
    {
        "type": "object",
        "properties": {
            "pattern": {"type": "string", "description": "A regular expression, e.g. 'def main' or 'TODO|FIXME'."},
            "path": {"type": "string", "description": "A folder or file to search. Defaults to '.'."},
            "glob": {"type": "string", "description": "Only files whose name matches this, e.g. '*.py'."},
            "ignore_case": {"type": "boolean", "description": "Match regardless of case. Defaults to false."},
            "max_results": {"type": "integer", "description": "Most matching lines to return. Defaults to 100."},
        },
        "required": ["pattern"],
    },
)
def grep(pattern: str, path: str = ".", glob: str | None = None, ignore_case: bool = False,
         max_results: int = 100, _skip=None, _base=None) -> str:
    regex = re.compile(pattern, re.IGNORECASE if ignore_case else 0)
    matches, more = [], 0
    for file in _walk(Path(path), _skip):
        if glob and not file.match(glob):
            continue
        try:
            if file.stat().st_size > 2_000_000:
                continue
            data = file.read_bytes()
        except OSError:
            continue
        if b"\0" in data[:8192]:
            continue  # A binary file.
        for number, line in enumerate(data.decode("utf-8", errors="replace").splitlines(), 1):
            if regex.search(line):
                if len(matches) < max_results:
                    line = line.strip()
                    matches.append(f"{_shown(file, _base)}:{number}: {line[:200]}{'...' if len(line) > 200 else ''}")
                else:
                    more += 1
    if not matches:
        return f"No matches for {pattern!r} in {path!r}."
    return "\n".join(matches) + (f"\n... and {more} more matching lines; narrow the search." if more else "")


@default_tools.tool(
    "Find files by name pattern, e.g. '**/*.py' (all Python files, in any folder) or 'src/*.js'. "
    "Returns matching paths, sorted. Skips .git, .venv, node_modules and the like.",
    {
        "type": "object",
        "properties": {
            "pattern": {"type": "string", "description": "A glob pattern; ** matches any number of folders."},
            "path": {"type": "string", "description": "The folder to search from. Defaults to '.'."},
        },
        "required": ["pattern"],
    },
)
def glob(pattern: str, path: str = ".", _skip=None, _base=None) -> str:
    root = Path(path)
    found = sorted(
        p for p in root.glob(pattern)
        if not SKIPPED_DIRS.intersection(p.relative_to(root).parts[:-1]) and not (_skip and _skip(p))
    )
    if not found:
        return f"No files match {pattern!r} in {path!r}."
    shown = [_shown(p, _base) + ("/" if p.is_dir() else "") for p in found[:200]]
    return "\n".join(shown) + (f"\n... and {len(found) - 200} more; use a narrower pattern." if len(found) > 200 else "")


@default_tools.tool(
    "Run a shell command in the current directory and return its exit code and output.",
    {
        "type": "object",
        "properties": {
            "command": {"type": "string", "description": "The command to run."},
            "timeout": {"type": "integer", "description": "Seconds before the command is stopped. Defaults to 60."},
        },
        "required": ["command"],
    },
    confirm=True,
)
def run_shell(command: str, timeout: int = 60) -> str:
    return run_command(command, timeout)


def run_command(command: str, timeout: int = 60, cwd: str | Path | None = None, wrapper: list[str] | None = None) -> str:
    """Run a shell command; `wrapper` is a program to run the shell inside (sandbox.py uses it)."""
    argv = [*wrapper, "/bin/sh", "-c", command] if wrapper else command
    try:
        done = subprocess.run(argv, shell=not wrapper, cwd=cwd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return f"Error: the command did not finish within {timeout} seconds"
    output = f"exit code: {done.returncode}\nstdout:\n{done.stdout}\nstderr:\n{done.stderr}"
    return output if len(output) <= 10_000 else output[:10_000] + "\n... [truncated]"


# --- helpers ---------------------------------------------------------------


def _walk(path: Path, skip=None):
    """Every file under path (or path itself), skipping SKIPPED_DIRS and whatever `skip` refuses."""
    if path.is_file():
        if not (skip and skip(path)):
            yield path
        return
    for folder, dirs, files in os.walk(path):
        dirs[:] = sorted(d for d in dirs if d not in SKIPPED_DIRS)
        for name in sorted(files):
            file = Path(folder) / name
            if not (skip and skip(file)):
                yield file


def _shown(path: Path, base: Path | None) -> str:
    """A path as the model should write it back: relative to base (the sandbox's workspace) or here."""
    for start in (base, Path.cwd()):
        if start is not None:
            try:
                return path.resolve().relative_to(Path(start).resolve()).as_posix()
            except ValueError:
                pass
    return str(path)

_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _safe_eval(node: ast.AST) -> float | int:
    """Evaluate a parsed arithmetic expression without using eval()."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
        left, right = _safe_eval(node.left), _safe_eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ValueError("exponent too large")
        return _OPERATORS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPERATORS:
        return _OPERATORS[type(node.op)](_safe_eval(node.operand))
    raise ValueError(f"unsupported expression: {ast.dump(node)}")
