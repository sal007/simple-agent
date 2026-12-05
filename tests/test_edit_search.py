"""Tests for edit_file, grep and glob (tools.py), and how the sandbox and the CLI handle them."""

import pytest

from simple_agent import sandbox
from simple_agent.cli import _confirm
from simple_agent.sandbox import Sandbox
from simple_agent.tools import default_tools

APP = "def add(a, b):\n    return a - b\n\n\ndef sub(a, b):\n    return a - b\n"


@pytest.fixture
def tools():
    registry = default_tools.copy()
    registry.approve = lambda name, arguments: True
    return registry


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "src" / "deep").mkdir(parents=True)
    (tmp_path / "src" / "app.py").write_text(APP)
    (tmp_path / "src" / "deep" / "util.py").write_text("# TODO: tidy\nVALUE = 42\n")
    (tmp_path / "README.md").write_text("Run app.py\n")
    (tmp_path / ".venv" / "lib").mkdir(parents=True)
    (tmp_path / ".venv" / "lib" / "big.py").write_text("VALUE = 1  # TODO\n")
    (tmp_path / "logo.png").write_bytes(b"\x89PNG\0\0TODO")
    return tmp_path


def test_edit_replaces_exactly_one_match(tools, project):
    result = tools.run("edit_file", {"path": "src/app.py", "old_text": "def add(a, b):\n    return a - b",
                                     "new_text": "def add(a, b):\n    return a + b"})
    assert result == "Edited src/app.py: replaced 1 occurrence, starting at line 1."
    assert (project / "src" / "app.py").read_text() == APP.replace("a - b", "a + b", 1)


def test_edit_refuses_ambiguous_or_missing_text(tools, project):
    result = tools.run("edit_file", {"path": "src/app.py", "old_text": "return a - b", "new_text": "x"})
    assert "appears 2 times" in result and "lines 2, 6" in result
    assert "was not found" in tools.run("edit_file", {"path": "src/app.py", "old_text": "return a*b", "new_text": "x"})
    assert "use write_file" in tools.run("edit_file", {"path": "src/app.py", "old_text": "", "new_text": "x"})
    assert (project / "src" / "app.py").read_text() == APP  # Nothing changed.

    result = tools.run("edit_file", {"path": "src/app.py", "old_text": "a - b", "new_text": "a + b", "replace_all": True})
    assert "replaced 2 occurrences" in result and "a - b" not in (project / "src" / "app.py").read_text()


def test_edit_asks_first(project):
    registry = default_tools.copy()
    registry.approve = lambda name, arguments: False
    assert "declined" in registry.run("edit_file", {"path": "src/app.py", "old_text": "add", "new_text": "plus"})
    assert (project / "src" / "app.py").read_text() == APP


def test_grep(tools, project):
    result = tools.run("grep", {"pattern": "TODO"})
    assert result == "src/deep/util.py:1: # TODO: tidy"  # Not .venv, not the binary file.
    assert tools.run("grep", {"pattern": "value", "ignore_case": True, "glob": "*.py"}) == "src/deep/util.py:2: VALUE = 42"
    assert tools.run("grep", {"pattern": "app", "path": "README.md"}) == "README.md:1: Run app.py"
    assert "more matching lines" in tools.run("grep", {"pattern": "a", "max_results": 1})
    assert "No matches" in tools.run("grep", {"pattern": "nothing-like-this"})
    assert "Error" in tools.run("grep", {"pattern": "("})  # A bad regex comes back as an error.


def test_glob(tools, project):
    assert tools.run("glob", {"pattern": "**/*.py"}) == "src/app.py\nsrc/deep/util.py"
    assert tools.run("glob", {"pattern": "*.py", "path": "src"}) == "src/app.py"
    assert tools.run("glob", {"pattern": "src/*"}) == "src/app.py\nsrc/deep/"
    assert "No files match" in tools.run("glob", {"pattern": "*.rs"})


def test_the_model_cannot_set_private_arguments(tools, project):
    # _skip and _base are for the sandbox; a model sending them is ignored.
    assert "TODO" in tools.run("grep", {"pattern": "TODO", "_skip": "nonsense"})


def test_the_sandbox_covers_them(project, tmp_path, monkeypatch):
    work = project / "src"
    (work / ".env").write_text("TOKEN=secret")
    (work / "link.txt").symlink_to(project / "README.md")  # Leads out of the workspace.
    monkeypatch.chdir(project / "src" / "deep")  # The workspace is used, not the current folder.
    registry = sandbox.apply(default_tools, Sandbox(work, os_sandbox="off"))
    registry.approve = lambda name, arguments: True

    assert registry.run("grep", {"pattern": "secret|Run|TODO"}) == "deep/util.py:1: # TODO: tidy"
    assert registry.run("glob", {"pattern": "*"}) == "app.py\ndeep/"
    assert "outside the workspace" in registry.run("grep", {"pattern": "x", "path": ".."})
    assert "outside the workspace" in registry.run("edit_file", {"path": "../README.md", "old_text": "Run", "new_text": "x"})
    assert "protected" in registry.run("edit_file", {"path": ".env", "old_text": "secret", "new_text": "x"})
    assert registry.run("edit_file", {"path": "app.py", "old_text": "def sub", "new_text": "def minus"}).startswith("Edited")


def test_the_approval_shows_a_diff(monkeypatch, capsys):
    monkeypatch.setattr("builtins.input", lambda prompt="": "y")
    assert _confirm("edit_file", {"path": "app.py", "old_text": "def add(a, b):\n    return a - b",
                                  "new_text": "def add(a, b):\n    return a + b"})
    out = capsys.readouterr().out
    assert "wants to edit app.py:" in out and "    -    return a - b\n    +    return a + b" in out
    assert "@@" not in out and "old_text" not in out


def test_the_editing_eval_tasks_can_pass():
    from pathlib import Path

    from simple_agent.agent import Agent
    from simple_agent.evals import load_tasks, run_task
    from simple_agent.providers.base import Message, Reply, ToolCall

    tasks = {t.id.split("/")[-1]: t for t in load_tasks([Path(__file__).parent.parent / "evals" / "editing.toml"])}
    assert set(tasks) == {"fix-a-bug", "find-a-definition", "rename-everywhere"}

    def scripted(*steps):
        class Provider:
            name, model = "fake", "fake"
            replies = [Reply(Message("assistant", text, calls), {}) for text, calls in steps]

            def chat(self, system, messages, tools, on_text=None):
                return self.replies.pop(0)

        return lambda: Agent(provider=Provider(), tools=default_tools.copy(), stream=False)

    edit = lambda path, old, new: ToolCall("e", "edit_file", {"path": path, "old_text": old, "new_text": new})  # noqa: E731
    runs = {
        "fix-a-bug": scripted(("", [edit("stats.py", "sum(values) * len(values)", "sum(values) / len(values)")]), ("Fixed.", [])),
        "find-a-definition": scripted(("", [ToolCall("g", "grep", {"pattern": "def parse_invoice"})]),
                                      ("It's in billing/invoices.py.", [])),
        "rename-everywhere": scripted(
            ("", [edit("billing/invoices.py", "def parse_invoice", "def read_invoice"),
                  edit("billing/payments.py", "parse_invoice", "read_invoice")]),  # Used twice there: refused.
            ("", [ToolCall("e2", "edit_file", {"path": "billing/payments.py", "old_text": "parse_invoice",
                                               "new_text": "read_invoice", "replace_all": True})]),
            ("Renamed.", []),
        ),
    }
    for name, make_agent in runs.items():
        result = run_task(tasks[name], make_agent, log=lambda line: None)
        assert result["passed"], (name, result["checks"])


def test_edit_keeps_windows_line_endings(tools, project):
    (project / "win.txt").write_bytes(b"one\r\ntwo\r\nthree\r\n")
    assert tools.run("edit_file", {"path": "win.txt", "old_text": "one\ntwo", "new_text": "one\n2"}).startswith("Edited")
    assert (project / "win.txt").read_bytes() == b"one\r\n2\r\nthree\r\n"
