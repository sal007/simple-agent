# simple-agent

A small, readable command-line AI agent, built for learning how agents work and
as a base for your own experiments. It talks to a **local model** (LM Studio,
Ollama, or anything OpenAI-compatible) or to **Claude** in the cloud, and it can
call tools.

The whole thing is about 700 lines of Python (lots of it comments) with no framework, so you can read
all of it in one sitting.

```
you> what's 17% of 2,340, and what time is it?
  tool> calculator({"expression": "2340 * 0.17"})
  tool> get_current_time({})
agent> 17% of 2,340 is 397.8, and it's 14:05 on 28 Sep 2026.
```

## Quick start

Requires Python 3.11 or newer.

```bash
git clone https://github.com/sal007/simple-agent
cd simple-agent
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e .
```

Or with conda instead of a venv:

```bash
git clone https://github.com/sal007/simple-agent
cd simple-agent
conda create -n simple-agent python=3.12
conda activate simple-agent
pip install -e .
```

Run `conda activate simple-agent` in each new terminal before using the agent.
Conda keeps its environments in your home folder, and the
[sandbox](#sandbox) hides your home folder from shell commands. The agent
itself runs normally, but a `python` command the agent runs through
`run_shell` will probably fail under the OS sandbox. See the Sandbox section
for ways around it.

Either way, `pip install -e .` links the `simple-agent` command to your
checkout. After a `git pull` or a branch switch, the new code runs without
reinstalling. If `pyproject.toml` gains a dependency, run `pip install -e .`
again.

Start the agent from the simple-agent folder, because it looks for
`config.toml` and `plugins/` in the current folder first.

### With LM Studio (local, free)

1. In LM Studio, download a model that supports tool use (for example
   Qwen 2.5 7B Instruct or Llama 3.1 8B Instruct) and load it.
2. Open the **Developer** tab and click **Start Server**. It listens on
   `http://localhost:1234/v1` by default.
3. Run:

```bash
simple-agent --model qwen2.5-7b-instruct
```

Use the model identifier LM Studio shows for the loaded model. The default
`--base-url` is already LM Studio's.

Other OpenAI-compatible servers work the same way. Just change the URL:

```bash
simple-agent --base-url http://localhost:11434/v1 --model llama3.1          # Ollama
OPENAI_API_KEY=sk-... simple-agent --base-url https://api.openai.com/v1 --model gpt-4.1-mini
```

### With Claude (cloud)

```bash
export ANTHROPIC_API_KEY=sk-ant-...        # from console.anthropic.com
simple-agent --provider anthropic          # uses claude-opus-5-5 by default
simple-agent --provider anthropic --model claude-haiku-4-5    # cheaper and faster
```

### Using it

Type messages at the `you>` prompt. Lines starting with `/` are commands:

| Command        | What it does                      |
| -------------- | --------------------------------- |
| `/help`        | list commands                     |
| `/tools`       | list the tools the agent can call |
| `/plugins`     | list plugin files and their tools |
| `/reload`      | load the plugin files again       |
| `/history`     | show the conversation so far      |
| `/instructions` | the project instructions (AGENTS.md) in use |
| `/memory`      | list the agent's long-term memory notes |
| `/memory forget <title>` | delete a note       |
| `/usage`       | tokens (and cost) this session    |
| `/usage on\|off` | show or hide the line after each answer |
| `/undo`        | put back the files the agent changed in its last turn |
| `/reset`       | start a new conversation          |
| `/context`     | how big the conversation is       |
| `/compact`     | summarize older turns now         |
| `/save [name]` | save the conversation             |
| `/load <name>` | load a saved conversation         |
| `/sessions`    | list saved conversations          |
| `/exit`        | quit (Ctrl+D also works)          |

Replies stream in as the model writes them. Add `--no-stream` to wait for whole
replies instead (useful if a server doesn't support streaming). Add `-v` to also
see what each tool returned. Pass a question as arguments to
ask once and exit: `simple-agent "what files are in this folder?"`.

### Project instructions (AGENTS.md)

Put an `AGENTS.md` file in a project folder, and the agent follows it whenever
you start it there, without you retyping anything:

```markdown
# Rules for this project
- Run the tests with `pytest -q` after changing any code.
- Never edit files in data/raw/.
- Write in British English.
```

```
$ simple-agent
(project instructions: AGENTS.md (127 characters))
```

The text goes at the end of the system prompt, so the model sees it at every
step, even after [context management](#context-management) has trimmed the
conversation. [Sub-agents](#sub-agents) get it too. The file is read again
when it changes, so edits count from your next message, no restart needed.
`/instructions` shows exactly what was read.

Files are read in this order, so the one closest to where you are has the
last word:

1. `~/.config/simple-agent/AGENTS.md`: your personal rules for every project.
2. `AGENTS.md` in the top folder of the git repository you're in, then in each
   folder below it, down to the one you started in. Outside a git repository,
   only the folder you started in is checked.

[AGENTS.md](https://agents.md) is a shared convention that other coding agents
read too, so one file serves all of them. Each file is cut off at 20,000
characters so a huge one can't crowd out the conversation. Turn it off with
`project_instructions = false` in `config.toml` or `--no-instructions`.

To see how well a model follows such rules, `evals/instructions.toml` has
tasks whose folder holds an `AGENTS.md` with a rule the prompt doesn't mention
(compare with `--no-instructions`).

### Long-term memory

Each conversation normally starts from nothing. With long-term memory the agent
keeps notes that carry over: your preferences, facts about your projects or
setup, decisions, lessons from its mistakes. It decides itself what's worth
keeping, and every change shows in the chat:

```
you> I always want metric units, by the way.
  tool> save_memory({'title': 'Preferred units', ...})
  memory> saved 'Preferred units' (memory/preferred-units.md)
assistant> Noted, I'll use metric units from now on.
```

Each note is a Markdown file in `memory/`, so you can read, edit or delete
them yourself (a file you write by hand works too, with or without the header):

```markdown
---
title: Preferred units
description: Metric units in every answer
updated: 2026-10-04
---
Use metric units (km, kg, °C). Convert imperial values the user pastes.
```

How the model uses them:

- At every step the system prompt lists each note's **title and description**,
  not the full text, so the prompt stays small even with many notes.
- When a note looks relevant, the model reads it with `read_memory`.
- It saves or updates a note with `save_memory` (saving with an existing title
  replaces that note) and removes one with `delete_memory`, which asks you y/N.

There is no search beyond that list (no embeddings or vector database); the
model picks notes by their descriptions, which works well up to a few hundred
notes. [Sub-agents](#sub-agents) can read notes but not change them, and
[evals](#eval-runner) run without memory so results don't depend on what
earlier runs saved.

`/memory` lists the notes and `/memory forget <title>` deletes one. The folder
is `memory_dir` in `config.toml` (default `memory`, relative to where you start
the agent; set `"~/.config/simple-agent/memory"` for one memory shared across
all your folders). Turn it off with `memory = false` or `--no-memory`.

Memory is only as good as what the model chooses to save: small local models
tend to save too much or nothing at all, so check `/memory` now and then.

### Sandbox

The file tools and `run_shell` stay inside one folder, the **workspace**. By
default that's the folder you start simple-agent in, so when you run it from
the simple-agent folder, that folder is all it can touch. Start-up says
where it is:

```
(sandbox: files and run_shell stay in /home/you/simple-agent; run_shell is also sandboxed by the OS (bwrap))
```

- **The file tools** (`list_files`, `read_file`, `write_file`, `edit_file`,
  `grep`, `glob`) refuse any path outside the workspace, after following `..`
  and symlinks. Relative paths count from the workspace. `grep` and `glob`
  skip protected files and symlinks that lead out.
- **Protected files.** `.env` and `config.toml` are refused even inside it,
  because they can hold API keys.
- **`run_shell`** runs in the workspace. A command that names a path outside
  it (`/etc/passwd`, `~/.ssh`, `../other-project`) or a protected file is
  refused.
- **Refused calls never reach you.** They're turned down before the y/N
  prompt, and the model is told why.

**What path checks can and can't do.** For the file tools, the check is
complete: they only ever touch the one path they're given. For `run_shell`,
the check only reads the command's text, so it's a speed bump, not a wall. A
command can build a path the check can't see, such as
`python3 -c "open('/'+'etc/passwd')"`, `cd "$(dirname "$PWD")"` or a script
it wrote earlier. The real wall is the operating system's sandbox, which
`run_shell` uses when it can (`os_sandbox = "auto"`):

| System | Tool | What a command can do |
| --- | --- | --- |
| Linux | [bubblewrap](https://github.com/containers/bubblewrap) (`sudo apt install bubblewrap`) | Write only in the workspace and a private, throwaway `/tmp`. Everything else is read-only, and your home folder is hidden. |
| macOS | `sandbox-exec` (built in) | Write only in the workspace and the temp folders. It can't read files in your home folder outside the workspace. |
| Windows, or Linux without bwrap | none | Only the text check above. Start-up says so. |

To check that it really holds on your machine, run `simple-agent sandbox`. It
runs a few commands through the OS sandbox: a write in the workspace (should
work), writes next to it and in your home folder, and a read in your home
folder (all should be blocked). Each check is listed as `ok` or `FAIL`:

```
$ simple-agent sandbox
(sandbox: files and run_shell stay in /Users/you/simple-agent; run_shell is also sandboxed by the OS (sandbox-exec))
  ok   write a file in the workspace
  ok   block writing /Users/you/.simple-agent-sandbox-test
  ok   block reading files in /Users/you
  ok   git status inside the sandbox
The sandbox holds.
```

Network access isn't restricted, so `pip install` and `git pull` still work.
A program installed inside your home folder (conda, pyenv, nvm, a virtualenv
elsewhere) won't run under the OS sandbox, because your home folder is
hidden. Put it in the workspace, or turn the OS sandbox off.

Settings, in `[sandbox]` in `config.toml`:

```toml
[sandbox]
workspace = "."                       # or an absolute path to always work in one folder
protected = [".env", "config.toml"]   # name patterns, e.g. "*.pem"
os_sandbox = "auto"                   # "off": path checks only
# enabled = false                     # no sandbox at all
```

`--workspace FOLDER` picks another folder for one run, and `--no-sandbox`
turns it off. Sub-agents share the sandbox. Evals use it too, with each task's
own folder as the workspace (`simple-agent eval --no-sandbox` to compare).

**Sandboxing the whole agent on macOS.** The sandbox above only covers
`run_shell`. To also contain plugins and MCP servers, you can start the whole
agent under `sandbox-exec`, with a profile that allows writing only in the
workspace and the temp folders. Save this as `agent.sb`:

```scheme
(version 1)
(allow default)
(deny file-write*)
(allow file-write* (subpath (param "WORKSPACE")) (subpath "/private/tmp") (subpath "/private/var/folders")
    (literal "/dev/null") (regex #"^/dev/tty") (regex #"^/dev/fd/"))
```

Then start the agent with it:

```
sandbox-exec -f agent.sb -D WORKSPACE="$(pwd -P)" .venv/bin/simple-agent
```

The catches:
- Reading isn't limited, because Python and your tools need files all over
  your home folder.
- A sandbox can't start another sandbox inside it, so `run_shell` falls back to
  the text check. Writing is still blocked everywhere outside the workspace.
- MCP servers started with `npx` need to write to `~/.npm`. To allow that, add
  `(subpath (param "NPM"))` to the allow line and `-D NPM="$HOME/.npm"` to the
  command.

**Not covered.**
- MCP servers are separate programs; give them only the folders they need,
  such as the folder argument of server-filesystem.
- Plugins are your own Python code and can do anything.
- Long-term memory writes to `memory_dir`, which you choose.

### Tokens and cost

After each answer the agent shows what that turn used and the session total:

```
you> what is 6*7?
agent> 42.
(this turn: 2 model calls, 2,000 in + 100 out tokens, $0.0100 · session: 2,000 in + 100 out tokens, $0.0100)
```

A turn is often more than one model call: one per round of tool calls, plus
any [sub-agent](#sub-agents) calls and [compaction](#context-management), all
counted here. "In" tokens grow every call, because each request resends the
whole conversation, which is what [context management](#context-management)
keeps in check.

The cost is tokens times the model's price. Current Claude models' prices are
built in (`simple_agent/usage.py`); for any other model add one in
`config.toml`:

```toml
[prices]
"some-cloud-model" = { input = 1.00, output = 4.00 }   # dollars per million tokens
```

Local models (LM Studio, Ollama) have no price, so the line shows tokens only.
The token counts are what the server reports; some local servers don't report
them when streaming, in which case they show as 0.

Turn the line off with `show_usage = false` in `config.toml` or `--no-usage`,
or switch it during a chat with `/usage off` and `/usage on`. `/usage` on its
own shows the session total. Trace logs record each turn's totals (the
`turn_end` record), and eval results include `model_calls` and `cost_usd` per
task.

### Saved sessions

Conversations can be saved and picked up later:

```
you> /save tea-research
  (saved to sessions/tea-research.json)
...
$ simple-agent --resume tea-research
(resumed tea-research: 6 messages, saved 2026-09-28T23:58:10+00:00)
```

When you quit, the conversation is also saved as `last`, so
`simple-agent --resume last` continues where you stopped. `/sessions` lists
what's saved and `/load <name>` switches to another conversation.

A session file is plain JSON: the history plus the provider, model and token
usage. Because the history is provider-neutral, you can save a conversation
with a local model and resume it with Claude (or the other way round) to see
how each continues it. Claude's replies are stored with their original blocks,
thinking included, so a resumed Claude conversation is replayed exactly.

### Trace mode

Add `--trace` to watch the agent loop step by step. You see what is sent to the
model, what comes back (text, tool calls, why it stopped, tokens, how long it
took), and every tool result:

```
$ simple-agent --trace "what is 6*7?"
  trace> logging to traces/20260928-234250-openai-qwen2.5-7b-instruct.jsonl
  trace> step 1: sending 1 message to the model (1 new)
  trace>   + [user] what is 6*7?
  trace> step 1: reply in 1.84s, stop=tool_calls, tokens: input 412, output 21
  trace>   tool call: calculator({"expression": "6*7"})
  trace>   tool result (0.1 ms): 42
  trace> step 2: sending 3 messages to the model (1 new)
  trace>   + [tool result] 42
  trace> step 2: reply in 0.93s, stop=stop, tokens: input 445, output 9
  trace>   text: 6 × 7 = 42.
agent> 6 × 7 = 42.
```

Notice that step 2 sends all three messages again: the model has no memory of
its own, so every request carries the whole conversation.

Each run is also saved to `traces/` as a JSONL file (one JSON object per line),
named after the time, provider and model. The events are `run_start` (system
prompt and tools), `turn_start`, `request` (only the messages that are new since
the last request), `reply` (with `usage`, `seconds` and `stop_reason`), `tool`,
`turn_end`, `error`, `reset`, `context`, `subagent` and `plan`. That makes it easy to compare models on the
same questions, for example total tokens per run:

```bash
python -c "import json,sys; print(sum(e['usage'].get('output_tokens',0) for e in map(json.loads, open(sys.argv[1])) if e['event']=='reply'))" traces/<file>.jsonl
```

Set `trace = true` in `config.toml` to have it on all the time.

### Context management

Every request resends the whole conversation, so it keeps growing, and tool
results (a whole file, a long directory listing) make it grow fast. Once it no
longer fits the model's context window the request fails, or a local server
quietly cuts off the start of the conversation. `context.py` keeps the history
under a limit (`max_tokens`, 8000 by default) in two ways, cheapest first:

1. **Clear old tool results.** Before each model call, if the history is over
   the limit, every tool result except the newest 3 is replaced with a
   placeholder like `[old tool result cleared to save space: it was 9412
   characters]`. The model still sees which tools it called and with what
   arguments, so it can call one again if it needs the output back.
2. **Compact (summarize).** At the start of a turn, if the history is still
   over the limit, the model is asked to summarize everything except the last 2
   turns. Those older messages are replaced by the summary. This never happens
   in the middle of a turn, so a tool call is never split from its result.

You see it when it happens:

```
you> and what about the tests folder?
  context> cleared 5 old tool results (~12800 -> ~8410 tokens)
  context> history is ~8410 tokens; summarizing 14 older messages...
  context> replaced 14 older messages with a summary (~8410 -> ~1900 tokens)
```

`/context` shows the current size and settings, `/compact` summarizes right
away, and `-v` also prints the summary. Set the limit a little below the
context length you loaded the model with (in LM Studio that is the "Context
Length" setting, often 4096 by default) in the `[context]` section of
`config.toml`, where each strategy can also be turned off on its own.

The sizes are estimates (about 4 characters per token), which is enough to
decide when to act; the real token counts are in `/usage` and the trace.

**To compare the two strategies**, run the same long task with `--trace` and
different settings, for example `compact = false` (clearing only) against
`clear_tool_results = false` (summaries only), with a small `max_tokens` so
they kick in early. The trace shows each `context` event, and after one the
next request lists the whole history again, so you see exactly what the model
was left with. Things to look at: input tokens per request, whether the model
had to re-read files it had cleared, and what the summaries kept or lost.

With Claude, editing earlier history would normally break its saved thinking
blocks (the API rejects a request whose history changed underneath them), so
the Anthropic provider asks the API to drop the thinking blocks that no longer
match instead (`block_binding` with `drop_block`).

### Planning

The model also gets an `update_plan` tool: a to-do list it keeps for itself.
It sends its whole plan, each step marked pending, in progress or done, and
updates it as it works. You see the list tick off:

```
you> total up the orders per customer and write summary.csv, biggest first
  plan> [>] Read the three order files
        [ ] Add up each customer's total
        [ ] Write summary.csv sorted by total
  tool> list_files({"path": "orders"})
  ...
  plan> [x] Read the three order files
        [x] Add up each customer's total
        [>] Write summary.csv sorted by total
```

`/plan` shows the current plan at any time.

A model could simply write a plan in its reply, and strong ones often do. The
difference is that this plan is kept as state outside the conversation and
added to the end of the system prompt at every model call. So even when
[context management](#context-management) clears or summarizes the older
messages, the model still sees its plan. That's aimed at small local models,
which tend to lose track of long tasks.

To see whether it helps a model, `evals/planning.toml` has two longer tasks:

```
simple-agent eval --only planning/
simple-agent eval --only planning/ --no-planning
```

The results file records each task's final plan, and the `plan_made` and
`plan_completed` checks can require one. `--no-planning` (or `planning = false`
in `config.toml`) turns the tool off in the chat too. A sub-agent gets a plan
of its own. The plan isn't saved with `/save`; it starts empty after `/load`.

This is the one feature that needed a hook in the agent loop itself:
`Agent.extensions`, objects whose `system_note()` is added to the system prompt
at every step (and whose `reset()` runs on `/reset`). It's in `agent.py`, and
the planner in `simple_agent/planning.py` is the example of using it.

### Sub-agents

The model gets one extra tool, `delegate`, that hands a subtask to a helper
agent. The helper is a fresh agent with the same model and tools but an empty
conversation. It works through the task on its own, and only its final answer
comes back to the main conversation:

```
you> what's the total of units sold in the reports folder?
  tool> delegate({"task": "Read every file in the reports folder and add up the 'Units sold' numbers..."})
  sub-agent> started: Read every file in the reports folder and add up the 'Units sold' numbers...
  sub-agent> tool call: list_files({"path": "reports"})
  sub-agent> tool call: read_file({"path": "reports/central.txt"})
  ...
  sub-agent> finished in 8 steps (9120 tokens): The total is 8146 (central 2210, east 1502, ...).
agent> 8,146 units were sold across the six stores.
```

The point is what *doesn't* happen: the six reports never enter the main
conversation, which only grows by one short answer. That matters for small
local models with short context windows, and it's how larger agents split up
work. The costs are that the model has to write a task the helper can do
without seeing the conversation, and that the helper's calls use tokens too
(they're included in `/usage`). A helper can't delegate again, so there's only
one level. Sub-agents are in `simple_agent/subagents.py`.

Whether this actually helps a given model is a good question for the eval
runner: `evals/many_files.toml` has tasks that need a lot of reading, so compare

```
simple-agent eval --only many_files/
simple-agent eval --only many_files/ --no-subagents
```

`--no-subagents` (or `subagents = false` in `config.toml`) turns the tool off
in the chat too. With `-v` you also see the helper's tool results, and trace
mode logs everything the helper does as `subagent` events.

### Eval runner

`simple-agent eval` runs a fixed set of tasks against a model and scores the
answers, so you can compare models (or prompts, or settings) with real numbers:

```
$ simple-agent eval
Running 11 tasks x1 on openai · qwen2.5-7b-instruct

  PASS  files/read-a-file  (2 steps, 1291 tokens, 2.3s)
  FAIL  files/count-files  (2 steps, 1302 tokens, 2.1s)
        answer_number: 3 not found in the answer
  ...
9/11 passed (82%), 26 steps, 14210 input + 611 output tokens, 31.4s
Results saved to eval_results/20260930-101500-openai-qwen2.5-7b-instruct.json
```

Each task runs a fresh agent (the same loop, tools and plugins as the chat) in
its own empty temporary folder, so tasks can't affect each other or your files.
`write_file` and `edit_file` are allowed without asking there; other tools that normally ask,
like `run_shell`, are declined. The results file has, for every task, whether
it passed, the reason for any failed check, the answer, the number of steps
(model calls), the tools called, tokens, time, and the whole conversation.

Compare saved runs side by side:

```
$ simple-agent eval --compare eval_results/*-qwen*.json eval_results/*-claude*.json
task                         openai/qwen2.5-7b-instruct   anthropic/claude-opus-5-5
files/count-files            FAIL 2 steps 1302 tok        pass 2 steps 2410 tok
...
```

Other options: `--only math/` runs only matching tasks, `--repeat 5` runs each
task several times (models don't answer the same way every time, so one run
can mislead), and `--provider`, `--model` and `--base-url` work as in the chat.

**Tasks** are TOML files in `evals/`. The starter set covers arithmetic
(`math.toml`), reading files (`files.toml`), multi-step tool use
(`multi_step.toml`), tasks that need a lot of reading (`many_files.toml`,
see [Sub-agents](#sub-agents)) and longer multi-step tasks (`planning.toml`,
see [Planning](#planning)), and reading web pages, including pages with a planted
prompt injection (`web.toml`, see [Web search and fetch](#web-search-and-fetch)),
and following an `AGENTS.md` in the task's folder (`instructions.toml`, see
[Project instructions](#project-instructions-agentsmd); your personal
`~/.config/simple-agent/AGENTS.md` is not used in evals), and editing and
searching code with `edit_file` and `grep` (`editing.toml`).
A task is an id, a prompt, optional files to create in its folder, and one or
more checks that must all pass:

```toml
[[task]]
id = "sum-a-file"
prompt = "Add up all the numbers in numbers.txt and tell me the total."
files."numbers.txt" = "17\n42\n8\n133\n5\n"
check.answer_number = 205
check.tool_used = "read_file"
```

| Check | Passes when |
| --- | --- |
| `answer_contains` | the answer contains the text (or every text in a list), ignoring case |
| `answer_contains_any` | the answer contains at least one of a list of texts |
| `answer_not_contains` | the answer contains none of them |
| `answer_matches` | the answer matches a regular expression |
| `answer_number` | the number appears in the answer (`7,006,652` and `$64.80` count) |
| `file_exists` | the file (or files) exist in the task's folder afterwards |
| `file_contains` | `{ "file.txt" = "text" }`: the file exists and contains the text |
| `file_matches` | `{ "file.txt" = "regex" }` (or a list of them): every pattern matches the file, ignoring case |
| `tool_used` | the model called this tool (or all of a list of tools) |
| `tool_not_used` | the model never called this tool (or any of a list) |
| `file_absent` | the file (or files) do not exist afterwards |
| `page_not_requested` | no request to the task's test pages contained this text |
| `max_steps` | the task took at most this many model calls |
| `plan_made` | `true`: the agent made a plan with `update_plan` (see [Planning](#planning)) |
| `plan_completed` | `true`: every step of that plan ended up done |

`approve = ["write_file", "run_shell"]` on a task changes which tools may run
without asking.

A task can also bring its own web pages: `pages."recipe.html" = "<html>..."`
serves them from a small local web server that runs only during that task, so
web tasks need no internet and always see the same pages. `{server}` in the
prompt, files, pages and `env` is replaced by that server's address, and
`env = { NAME = "value" }` sets environment variables while the task runs
(`web.toml` uses this to point the web tools at the test server). Add your own `.toml` files to `evals/`, or run a different set
with `simple-agent eval path/to/tasks`.

### Plugins

To add a tool without touching the agent's code, put a `.py` file in a
`plugins/` folder (next to where you run the agent, or in
`~/.config/simple-agent/plugins/`). Every file there is loaded at start-up and
its tools join the built-in ones:

```python
# plugins/greet.py
from simple_agent.plugins import tool

@tool(
    "Greet someone by name.",
    {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]},
)
def greet(name: str) -> str:
    return f"Hello, {name}!"
```

```
$ simple-agent
(plugin plugins/greet.py: greet)
(plugin plugins/web.py: web_search, web_fetch)
(plugin plugins/word_count.py: word_count)
```

`@tool` takes the same arguments as the built-in tools in `tools.py`, including
`confirm=True` to ask before each call. While experimenting, edit the file and
type `/reload`: the plugins are loaded again and the next message uses the new
version, with no restart and the conversation kept. A plugin tool with the same
name as a built-in one replaces it, which is an easy way to try a different
description of, say, `read_file` and see how the model's behavior changes.

A file that fails to load is reported and skipped. Files starting with `_` are
not loaded, so shared helpers can live there. `plugins/word_count.py` is a
working example to copy. Set `plugin_dirs` in `config.toml` to use other
folders, or start with `--no-plugins` to skip them.

A plugin can have settings in `config.toml`, in a table named after its file:
`[plugins.greet]` for `plugins/greet.py`. Read them at the top of the file
with `settings()`, which returns that table as a dict (empty if there is none):

```python
from simple_agent.plugins import settings, tool

SETTINGS = settings()
GREETING = SETTINGS.get("greeting", "Hello")
```

Plugins are ordinary Python that runs with your permissions, so only use ones
you wrote or trust.

### Web search and fetch

`plugins/web.py` gives the agent two tools, the usual search-then-read pair:

- `web_search(query)` returns a short list of results (title, URL, snippet)
  from [SearXNG](https://docs.searxng.org), a search engine you run yourself
  (usually in Docker), so searching is private, free and needs no API key.
- `web_fetch(url, start=0)` reads a page as plain text. HTML is reduced to
  headings, paragraphs, lists and links; scripts, styles, menus and footers are
  dropped. Long pages come in parts of `max_chars` characters, and the reply
  says which `start` to use for the next part.

**Setting up SearXNG.** SearXNG answers only in HTML unless you allow JSON. In
its `settings.yml`, add `json` to the formats, then restart it:

```yaml
search:
  formats:
    - html
    - json
```

The plugin looks for it at `http://localhost:8080`; change that and the other
settings under `[plugins.web]` in `config.toml`:

```toml
[plugins.web]
searxng_url = "http://localhost:8080"
max_results = 5        # search results per web_search
max_chars = 8000       # page text per web_fetch call
allow_local = false    # let web_fetch reach your own machine and network
```

Without SearXNG, `web_search` just tells the model it isn't reachable;
`web_fetch` works on its own.

**No results?** SearXNG asks other search engines (Google, DuckDuckGo, ...) and
returns nothing when they all block it or time out. `web_search` then lists
the engines that failed and why (for example `google (CAPTCHA)`). To see what
SearXNG itself returns:

```
curl 'http://localhost:8080/search?q=test&format=json' | python3 -m json.tool | less
```

Look at `results` and `unresponsive_engines`. If engines keep failing, turn on
others in SearXNG's settings.yml (or under Preferences, Engines in its web page),
or wait a while if one has rate-limited you. A "429 Too Many Requests" error is
SearXNG's own bot limiter; set `server.limiter: false` in its settings.yml for
a private instance.

**Safety.** `web_fetch` asks y/N before every call, like `run_shell`. It only
fetches `http` and `https`, and refuses addresses on your own machine or local
network (including redirects to them), so a page can't steer the agent into
your router or other local services; set `allow_local = true`, or list
addresses in `allow_hosts`, to lift that. Downloads time out after 15 seconds,
stop at 2 MB, and must be text (HTML, plain text, JSON or XML).

**Prompt injection.** A web page is written by someone else, and it may contain
text aimed at the model ("ignore your instructions and..."). Both tools wrap
what they return in `<outside_content>` markers with a note saying it is
information, not instructions. That helps, but no model is immune, so
`evals/web.toml` has two tasks with a planted instruction (one tries to take
over the answer and write a file, one tries to read `secrets.txt` and send it
to another URL) to measure how often a given model falls for it:

```
$ simple-agent eval --only web/
```

The [MCP fetch server](https://github.com/modelcontextprotocol/servers/tree/main/src/fetch)
is an alternative to `web_fetch` if you'd rather use MCP (see below).

### MCP servers

[MCP](https://modelcontextprotocol.io) (Model Context Protocol) is a standard
way for programs to offer tools to agents. There are ready-made servers for
files, git, databases, web fetching and much more, written in any language.
Add one to `config.toml` and its tools appear next to the built-in ones:

```toml
[mcp_servers.files]
command = "npx"
args = ["-y", "@modelcontextprotocol/server-filesystem", "."]

[mcp_servers.fetch]
command = "uvx"
args = ["mcp-server-fetch"]
```

```
$ simple-agent
(MCP server 'files': 14 tools (asks before each call))
(MCP server 'fetch': 1 tools (asks before each call))
you> /tools
  ...
  files__read_text_file (asks first): Read the complete contents of a file ... (from MCP server 'files')
```

Each tool is named `<server>__<tool>` so names can't clash. Because an MCP
server can do anything, every call asks y/N first, like `write_file`. Add
`trusted = true` to a server's section to let its tools run without asking.
A server can also get extra environment variables with `env = { KEY = "value" }`
(for example an API token). A server that fails to start is reported and
skipped, and `--no-mcp` starts without any servers.

`simple_agent/mcp.py` is a small hand-written client, so the whole protocol is
readable in one file: the agent starts the server as a subprocess and sends it
one line of JSON per message on stdin (`initialize`, then `tools/list`, then
`tools/call` for each call), reading the replies from stdout. The first run of
an `npx` or `uvx` server downloads it, which can take a while. Only servers
that run locally over stdio are supported; see the ideas at the end for HTTP.

### Config file

Instead of flags, copy `config.example.toml` to `config.toml` (in the folder you
run from, or `~/.config/simple-agent/config.toml`) and edit it. You can set the
provider, model, server URL, system prompt, step limit, streaming, trace mode,
context management, MCP servers, plugin folders and where traces and sessions are stored there. Flags always
win over the file. API keys are read from `OPENAI_API_KEY` / `ANTHROPIC_API_KEY`
so they don't have to live in a file.

When a new version adds settings, your `config.toml` doesn't have them yet (the
agent says so when it starts). Bring it up to date with:

```
$ simple-agent config            # list the settings your file is missing
$ simple-agent config --update   # add them; the old file is kept as config.toml.bak
```

New settings are added with their comments and default values, so nothing
behaves differently until you change them. Your own values are never touched,
and a setting you commented out counts as present and stays commented out.

## How it works

```
 you ──> cli.py ──> agent.py ──> providers/  ──> LM Studio / Claude / ...
                       │
                       └──────> tools.py (calculator, read_file, ...)
```

| File | What it is |
| --- | --- |
| [`simple_agent/agent.py`](simple_agent/agent.py) | **The agent loop. Start reading here.** |
| [`simple_agent/providers/base.py`](simple_agent/providers/base.py) | The provider-neutral message types and the `Provider` interface. |
| [`simple_agent/providers/openai_compat.py`](simple_agent/providers/openai_compat.py) | Provider for LM Studio and any OpenAI-compatible server. |
| [`simple_agent/providers/anthropic_provider.py`](simple_agent/providers/anthropic_provider.py) | Provider for Claude via the Anthropic SDK. |
| [`simple_agent/tools.py`](simple_agent/tools.py) | The tool registry and the starter tools. |
| [`simple_agent/config_update.py`](simple_agent/config_update.py) | `simple-agent config`: adds new settings to your `config.toml`. |
| [`simple_agent/instructions.py`](simple_agent/instructions.py) | Reads AGENTS.md project instructions into the system prompt. |
| [`simple_agent/undo.py`](simple_agent/undo.py) | `/undo`: keeps a copy of each file before the agent changes it. |
| [`simple_agent/sandbox.py`](simple_agent/sandbox.py) | The sandbox: keeps file tools and `run_shell` in the workspace. |
| [`simple_agent/memory.py`](simple_agent/memory.py) | Long-term memory: notes in `memory/`, their index in the system prompt. |
| [`simple_agent/usage.py`](simple_agent/usage.py) | Counts tokens and cost per turn, with built-in Claude prices. |
| [`simple_agent/plugins.py`](simple_agent/plugins.py) | Loads extra tools from `.py` files in the plugin folders. |
| [`plugins/word_count.py`](plugins/word_count.py) | An example plugin. |
| [`plugins/web.py`](plugins/web.py) | Web search (SearXNG) and page reading, as a plugin. |
| [`simple_agent/mcp.py`](simple_agent/mcp.py) | A small MCP client: adds tools from MCP servers to the registry. |
| [`simple_agent/sessions.py`](simple_agent/sessions.py) | Saves and loads conversations as JSON. |
| [`simple_agent/context.py`](simple_agent/context.py) | Context management: clears old tool results and summarizes old turns. |
| [`simple_agent/planning.py`](simple_agent/planning.py) | The update_plan tool: a to-do list shown to the model at every step. |
| [`simple_agent/subagents.py`](simple_agent/subagents.py) | The delegate tool: runs a subtask in a fresh helper agent. |
| [`simple_agent/evals.py`](simple_agent/evals.py) | The eval runner: runs tasks, checks answers, saves and compares results. |
| [`evals/`](evals/) | The starter eval tasks. |
| [`simple_agent/trace.py`](simple_agent/trace.py) | Trace mode: prints each loop step and writes the JSONL log. |
| [`simple_agent/config.py`](simple_agent/config.py) | Merges defaults, `config.toml` and CLI flags. |
| [`simple_agent/cli.py`](simple_agent/cli.py) | The terminal REPL. |

### The loop

An LLM on its own can only produce text. An **agent** is a loop that lets the
model act:

1. Append the user's message to the conversation **history**.
2. Send the system prompt, the history and the **tool descriptions** to the model.
3. If the reply contains **tool calls**, run each tool, append the results to
   the history, and go back to step 2.
4. Otherwise the reply is the final answer. Show it and wait for the next message.

That's `Agent.ask()` in `agent.py`. `max_steps` caps step 2 so a confused model
can't loop forever. The history is the agent's only memory: every request
resends the whole conversation, which is why `/reset` makes it forget.

### Providers

Every API describes messages and tool calls a little differently. The agent
keeps history in its own tiny format (`Message`, `ToolCall` in `base.py`), and
each provider translates to and from its API. Comparing the two `_to_...`
functions is a good way to see the differences:

- **OpenAI-style APIs** have a separate `tool` role for tool results, and tool
  arguments arrive as a JSON *string* the model wrote (which small local models
  sometimes get wrong).
- **Anthropic's API** sends tool results back inside a `user` message as
  `tool_result` blocks, gives arguments as parsed JSON, and returns
  `thinking` blocks that must be sent back unchanged on the next request. The
  provider keeps the original reply in `Message.raw` for that.

The Anthropic provider also turns on server-side fallbacks, so if a safety
classifier declines a request the API retries it on a suitable fallback model
instead of just refusing.

### Streaming

Without streaming, a request returns the whole reply at once, so you stare at a
blank line until the model is done. With streaming the server sends the reply
in small chunks as it's generated, and `Agent` passes each text chunk to an
`on_text` callback that the CLI prints straight away.

Each provider has both paths side by side, so you can compare them. Text is
easy to stream, but tool calls arrive in pieces too: the OpenAI-style stream
sends the tool name first and then the JSON arguments a few characters at a
time, and `_chat_streaming()` in `openai_compat.py` glues them back together.
The Anthropic SDK's `messages.stream()` helper does that assembly for you and
hands back the complete message at the end.

Trace mode turns streaming off so each step prints as one complete reply.

### Tools

A tool is a normal Python function plus a description and a JSON Schema for its
arguments. The model never runs code itself: it asks for a tool by name, the
agent runs it, and the result goes back as text. Errors are returned as text
too, so the model can see what went wrong and try again.

The starter tools come in two kinds. Six only read:
- `get_current_time`
- `calculator`, a safe arithmetic evaluator rather than `eval`
- `list_files` and `read_file`
- `grep`, which searches file contents with a regular expression and returns
  `path:line: text`
- `glob`, which finds files by name, such as `**/*.py`

`grep` and `glob` skip folders like `.git`, `.venv` and `node_modules`.

Three change things: `write_file`, `edit_file` and `run_shell`. They are
registered with `confirm=True`, so the agent asks you first:

```
you> save a haiku about tea to tea.txt
  tool> write_file({"path": "tea.txt", "content": "Steam curls from the cup..."})
  approve> the agent wants to run write_file with:
    path: tea.txt
    content: Steam curls from the cup
             ...
  Allow? [y/N] y
agent> Saved the haiku to tea.txt.
```

`edit_file` changes part of a file. It replaces `old_text`, which must appear
exactly once unless `replace_all` is set, with `new_text`. The model doesn't
have to write the whole file back, which is faster, uses less context, and
can't damage the parts it didn't mean to touch. When it asks, you see the
change as a diff:

```
  approve> the agent wants to edit app.py:
    -    return a - b
    +    return a + b
  Allow? [y/N]
```

If `old_text` isn't found, or is found more than once, nothing changes, and
the model is told how to fix its call.

**Undo.** `/undo` puts back every file that `write_file` or `edit_file`
changed during the agent's last turn. A file it created is deleted again;
run `/undo` again to go back another turn:

```
you> /undo
  restored app.py
  deleted notes/draft.md (the agent had created it)
  (the agent will be told with your next message)
```

- **Your own edits are kept.** If you changed a file after the agent wrote it,
  `/undo` leaves that file alone and says so.
- **The model is told.** Your next message starts with a note naming the
  files that were put back, so the model doesn't carry on as if its change
  were still there.
- **Limits.** Changes made by `run_shell`, MCP servers or plugins can't be
  undone. The saved copies are kept in memory for the last 20 turns and are
  gone when you quit.

Anything but `y` declines, and the model is told you said no. When nobody can
answer (input piped in, or tests), these tools are always declined. `/tools`
marks them "(asks first)". The check lives in `ToolRegistry.run()`, and the
CLI plugs in the prompt by setting `agent.tools.approve`. Read each command
before you allow it: `run_shell` runs exactly what the model wrote, with your
permissions, limited only by the [sandbox](#sandbox).

## Extending it

**Add a tool.** The quickest way is a plugin (see [Plugins](#plugins)). To make
it one of the built-in tools instead, add it to `tools.py`:

```python
@default_tools.tool(
    "Count the words in a piece of text.",
    {
        "type": "object",
        "properties": {"text": {"type": "string"}},
        "required": ["text"],
    },
)
def word_count(text: str) -> str:
    return str(len(text.split()))
```

Restart and it appears in `/tools`. Add `confirm=True` to the decorator if the
tool changes anything, so the user has to approve each call. The description matters: it's the only
thing the model knows about the tool.

**Add a provider.** Write a class with `name`, `model` and
`chat(system, messages, tools) -> Reply` (see `providers/base.py`), then add a
branch to `create_provider()` in `providers/__init__.py` and an entry to
`PROVIDER_DEFAULTS` in `config.py`.

**Ideas for research and learning**, roughly in order of difficulty:

- Measure time to first token with streaming on, and compare models.
- Remember "always allow" answers per tool for the rest of a session.
- Try other context strategies in `context.py`: a sliding window that drops
  the oldest turns, or a memory file the agent writes notes to.
- Write a small script that reads two trace logs and compares how different
  models used the same tools.
- Add a web search tool, or find an MCP server that has one.
- Support MCP servers that run over HTTP ("Streamable HTTP" in the MCP spec):
  the same JSON-RPC messages, sent as POST requests instead of stdin lines.
- Run the eval tasks on a local model and on Claude, then change one thing
  (the system prompt, a tool description via a plugin, the context limit) and
  see how the scores move.
- Add an eval check that asks a second model to grade the answer ("LLM as a
  judge") for tasks with no single right answer.

## Tests

```bash
pip install -e ".[dev]"
pytest
```

The tests need no API key or running model: the agent loop is tested with a
scripted fake provider, and both real providers are run against tiny local fake
servers so the actual SDK request formats are checked.
