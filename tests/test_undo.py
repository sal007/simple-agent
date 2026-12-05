"""Tests for /undo (undo.py): putting back the files the agent changed."""

import pytest

from simple_agent import sandbox, undo
from simple_agent.agent import Agent
from simple_agent.cli import _ask, _command, Printer, main
from simple_agent.providers.base import Message, Reply, ToolCall
from simple_agent.sandbox import Sandbox
from simple_agent.subagents import enable as enable_subagents
from simple_agent.tools import default_tools
from simple_agent.undo import UndoLog


class Scripted:
    name, model = "fake", "fake"

    def __init__(self, *replies):
        self.replies = list(replies)
        self.seen = []

    def chat(self, system, messages, tools, on_text=None):
        self.seen.append(messages[-1].content)
        return self.replies.pop(0)


def say(text="", *calls):
    return Reply(Message("assistant", text, list(calls)), {})


def write(path, content, id="w"):
    return ToolCall(id, "write_file", {"path": path, "content": content})


def edit(path, old, new, id="e"):
    return ToolCall(id, "edit_file", {"path": path, "old_text": old, "new_text": new})


@pytest.fixture
def folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "app.py").write_text("x = 1\n")
    return tmp_path


def agent_with(*replies):
    agent = Agent(provider=Scripted(*replies), tools=default_tools.copy(), stream=False)
    agent.tools.approve = lambda name, arguments: True
    log = undo.enable(agent)
    return agent, log


def ask(agent, log, text):
    log.start_turn()
    return agent.ask(log.take_note(text))


def test_undo_restores_edits_and_deletes_new_files(folder):
    agent, log = agent_with(
        say("", edit("app.py", "x = 1", "x = 2"), write("new.txt", "hello")),
        say("", edit("app.py", "x = 2", "x = 3", id="e2")),  # Edited twice: the oldest copy wins.
        say("Done."),
    )
    ask(agent, log, "change things")
    assert (folder / "app.py").read_text() == "x = 3\n" and (folder / "new.txt").exists()

    assert sorted(log.undo()) == ["deleted new.txt (the agent had created it)", "restored app.py"]
    assert (folder / "app.py").read_text() == "x = 1\n" and not (folder / "new.txt").exists()
    assert log.undo() == []  # Nothing left.


def test_each_undo_goes_back_one_turn(folder):
    agent, log = agent_with(
        say("", edit("app.py", "x = 1", "x = 2")), say("one"),
        say("nothing to change"),  # A turn without changes doesn't count.
        say("", edit("app.py", "x = 2", "x = 3")), say("two"),
    )
    for text in ("first", "second", "third"):
        ask(agent, log, text)
    assert log.undo() == ["restored app.py"] and (folder / "app.py").read_text() == "x = 2\n"
    assert log.undo() == ["restored app.py"] and (folder / "app.py").read_text() == "x = 1\n"


def test_failed_and_refused_calls_are_not_tracked(folder):
    agent, log = agent_with(say("", edit("app.py", "nope", "x")), say("Couldn't."))
    ask(agent, log, "try")
    assert log.undo() == []

    agent.tools.approve = lambda name, arguments: False
    agent.provider.replies = [say("", write("app.py", "gone")), say("Declined.")]
    ask(agent, log, "again")
    assert log.undo() == [] and (folder / "app.py").read_text() == "x = 1\n"


def test_later_edits_by_you_are_kept(folder):
    agent, log = agent_with(say("", edit("app.py", "x = 1", "x = 2"), write("b.txt", "b")), say("Done."))
    ask(agent, log, "go")
    (folder / "app.py").write_text("x = 2  # my own change\n")
    lines = log.undo()
    assert "left app.py as it is: it changed again after the agent wrote it" in lines
    assert (folder / "app.py").read_text() == "x = 2  # my own change\n" and not (folder / "b.txt").exists()


def test_the_model_is_told_with_the_next_message(folder):
    agent, log = agent_with(say("", edit("app.py", "x = 1", "x = 2")), say("Done."), say("OK."))
    ask(agent, log, "go")
    log.undo()
    ask(agent, log, "what now?")
    told = agent.provider.seen[-1]
    assert told.startswith("(Note: I undid file changes you made earlier: restored app.py.") and told.endswith("what now?")
    assert log.take_note("later") == "later"  # Only once.


def test_sub_agent_changes_count_and_sandbox_paths_work(folder):
    agent = Agent(provider=Scripted(
        say("", ToolCall("d", "delegate", {"task": "edit it"})),
        say("", edit("app.py", "x = 1", "x = 5")), say("helper done"),
        say("Done."),
    ), tools=default_tools.copy(), stream=False)
    agent.tools.approve = lambda name, arguments: True
    log = undo.enable(agent)
    sandbox.enable(agent, Sandbox(folder, os_sandbox="off"))  # Undo inside, sandbox outside, as in the CLI.
    enable_subagents(agent)
    ask(agent, log, "go")
    assert (folder / "app.py").read_text() == "x = 5\n"
    assert log.undo() == ["restored app.py"] and (folder / "app.py").read_text() == "x = 1\n"


def test_only_so_many_turns_are_kept(folder, monkeypatch):
    monkeypatch.setattr(undo, "MAX_TURNS", 2)
    log = UndoLog()
    tracked = log.track(lambda path, content: (folder / path).write_text(content))
    for i in range(4):
        log.start_turn()
        tracked(path="app.py", content=f"x = {i + 10}\n")
    assert len(log.turns) == 2


def test_the_command(folder, capsys):
    agent, log = agent_with(say("", write("app.py", "x = 9\n")), say("Done."))
    _command(agent, "/undo")
    assert "nothing to undo" in capsys.readouterr().out
    _ask(agent, Printer(False), "go")
    _command(agent, "/undo")
    out = capsys.readouterr().out
    assert "  restored app.py" in out and "told with your next message" in out
    assert (folder / "app.py").read_text() == "x = 1\n"


def test_the_cli_has_the_command(folder, monkeypatch, capsys):
    lines = iter(["/undo", "/exit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(lines))
    assert main(["--no-plugins", "--no-usage"]) == 0
    assert "nothing to undo" in capsys.readouterr().out
