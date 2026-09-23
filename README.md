# Autonomous Coding Agent

A LangGraph agent that takes a plain-English development request, inspects a
local repository, plans a change, writes the code, and runs the tests.

**Status: Phase 1 (linear pipeline).** No debug loop, no reviewer, no sandbox yet.

## SAFETY — read this before running

This version runs generated code **on your machine, as you**. `pytest` imports
and executes whatever the model just wrote. Treat every run as running untrusted
code.

What is protected:

- **Filesystem.** Every path from the model goes through `Workspace._resolve`,
  which fully resolves it (following symlinks) and rejects anything outside
  `workspace/target_repo`. Absolute paths, `..`, and symlinks pointing out are
  all refused. `.env`, SSH keys and similar names are refused even inside it.
- **Commands.** `run_command` takes an argv list with `shell=False`, so there is
  no shell to inject into. The model does not choose commands at all — the
  Tester builds the `pytest` invocation itself.
- **Secrets.** Prompts never contain environment variables. `.env` sits outside
  the workspace, so the agent cannot read it even if it tries.

What is **not** protected: the test process itself. Generated code can open
sockets, read your home directory, and delete files — the sandbox constrains
what the *agent* writes, not what the *tests* do once pytest imports them.
Phase 4 moves execution into Docker. Until then, only point this at a
throwaway repository.

## Setup

```bash
.venv/Scripts/python.exe -m pip install -r requirements.txt
cp .env.example .env     # then add your API key
```

The provider is chosen entirely by `.env` (`LLM_PROVIDER` / `LLM_MODEL`) via
LangChain's `init_chat_model`. Switching vendors is a config change.

## Run

```bash
.venv/Scripts/python.exe -m app.main "Add a divide() function to calculator.py and add tests for division by zero."
```

Useful flags:

- `--dry-run` — plan and generate code, write nothing. Always worth doing first.
- `--workspace PATH` — point at a different repository.
- `--log-level DEBUG` — show full test output and tool calls.

Exit code is 0 if the tests passed, 1 if they did not.

Restore the practice repo afterwards:

```bash
git checkout -- workspace/target_repo
```

## The agent's own tests

```bash
.venv/Scripts/python.exe -m pytest
```

These need no API key: the graph test drives the whole pipeline with a scripted
model, so it verifies wiring, file writes and the real pytest run for free.

## Architecture

```
START -> planner -> analyst -> coder -> tester -> END
```

| Node | Does | LLM? |
|---|---|---|
| `planner` | request -> concrete, verifiable steps | yes |
| `analyst` | picks and reads only the files that matter | yes |
| `coder` | writes full file contents through the sandbox | yes |
| `tester` | runs pytest, records exit code / stdout / stderr | **no** |

The Tester has no LLM on purpose. Whether tests passed is a fact decided by an
exit code, never something to ask a model about.

```
app/
  config.py         provider-agnostic LLM construction, settings
  schemas.py        Pydantic models for structured LLM output
  graph/
    state.py        the TypedDict that flows through the graph
    workflow.py     graph assembly and dependency injection
  agents/           one node per file
  tools/
    filesystem.py   the sandbox — the only place paths are validated
    terminal.py     subprocess execution, no shell
  prompts/          static system prompts as .txt
workspace/target_repo/   the only directory the agent may modify
```

## Roadmap

- **Phase 2** — conditional routing, debugger, bounded retry loop.
- **Phase 3** — reviewer, git diff, human approval checkpoint.
- **Phase 4** — Docker sandbox, FastAPI, streaming, GitHub PRs.
