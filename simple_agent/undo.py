"""/undo: put back the files the agent changed in its last turn.

Before write_file or edit_file changes a file, we keep a copy of what was
there (or note that the file didn't exist). The copies are grouped by turn,
one turn per message you send, so /undo restores every file the last turn
changed, and running it again goes back another turn.

  - A file the agent created is deleted again; one it changed gets its old
    contents back. Sub-agents' changes count as part of the turn.
  - If a file changed again after the agent wrote it (you edited it, say),
    /undo leaves it alone and says so, rather than throw your edit away.
  - Only write_file and edit_file are tracked. What run_shell, MCP servers
    or plugins did can't be undone.
  - The copies live in memory: they're gone when you quit.

The model is told on your next message which files were put back, so it
doesn't carry on as if its change were still there.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

from .tools import Tool, ToolRegistry

TRACKED_TOOLS = ("write_file", "edit_file")
MAX_TURNS = 20  # Turns kept for /undo; older ones are forgotten.


@dataclass
class Change:
    path: Path
    before: bytes | None  # None: the file didn't exist.
    after: str = ""  # Hash of the file right after the agent's last write, to spot later edits.


@dataclass
class UndoLog:
    turns: list[dict[Path, Change]] = field(default_factory=list)
    note: str = ""  # Told to the model with your next message, after an /undo.

    def start_turn(self) -> None:
        if self.turns and not self.turns[-1]:
            return  # The last turn changed nothing; reuse it.
        self.turns.append({})
        del self.turns[:-MAX_TURNS]

    def track(self, func):
        """Wrap a file-writing tool so the file is saved before the tool changes it."""

        def run(path: str, **arguments):
            target = Path(path).expanduser().resolve()
            before = _read(target)
            result = func(path=path, **arguments)
            after = _read(target)
            if after != before:
                if not self.turns:
                    self.start_turn()
                turn = self.turns[-1]
                change = turn.setdefault(target, Change(target, before))  # Keep the oldest copy.
                change.after = _hash(after)
            return result

        return run

    def undo(self) -> list[str]:
        """Restore the last turn that changed files. Returns a line per file."""
        while self.turns and not self.turns[-1]:
            self.turns.pop()
        if not self.turns:
            return []
        lines, restored, deleted = [], [], []
        for change in self.turns.pop().values():
            shown = _shown(change.path)
            if _hash(_read(change.path)) != change.after:
                lines.append(f"left {shown} as it is: it changed again after the agent wrote it")
                continue
            if change.before is None:
                change.path.unlink(missing_ok=True)
                lines.append(f"deleted {shown} (the agent had created it)")
                deleted.append(shown)
            else:
                change.path.write_bytes(change.before)
                lines.append(f"restored {shown}")
                restored.append(shown)
        parts = [f"restored {', '.join(restored)}" if restored else "", f"deleted {', '.join(deleted)}" if deleted else ""]
        if restored or deleted:
            undone = "; ".join(p for p in parts if p)
            self.note += ("\n" if self.note else "") + (
                f"(Note: I undid file changes you made earlier: {undone}. Those files are back as they were "
                "before your change.)"
            )
        return lines

    def take_note(self, text: str) -> str:
        """The message to send, with the note about an /undo in front of it if there is one."""
        note, self.note = self.note, ""
        return f"{note}\n\n{text}" if note else text

    # The log is an Agent extension only so /undo can find it (see log_of); it adds nothing to the prompt.
    def system_note(self) -> str:
        return ""

    def reset(self) -> None:
        pass  # /reset starts a new conversation, but the files stay changed, so /undo still works.


def apply(registry: ToolRegistry, log: UndoLog) -> ToolRegistry:
    """A copy of the registry whose write_file and edit_file are tracked for /undo."""
    registry = registry.copy()
    for name in TRACKED_TOOLS:
        tool = registry.get(name)
        if tool:
            registry._tools[name] = Tool(tool.spec, log.track(tool.func), tool.confirm, tool.check)
    return registry


def enable(agent, log: UndoLog | None = None) -> UndoLog:
    log = log or UndoLog()
    agent.tools = apply(agent.tools, log)
    agent.extensions.append(log)
    return log


def log_of(agent) -> UndoLog | None:
    return next((e for e in agent.extensions if isinstance(e, UndoLog)), None)


def _read(path: Path) -> bytes | None:
    try:
        return path.read_bytes()
    except (FileNotFoundError, IsADirectoryError, NotADirectoryError):
        return None


def _hash(data: bytes | None) -> str:
    return "missing" if data is None else hashlib.sha256(data).hexdigest()


def _shown(path: Path) -> str:
    try:
        return path.relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return str(path)
