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
  the workspace, so the agent cannot read it even if it tries. Running locally
  via Ollama, no code or prompt leaves your machine at all.

What is **not** protected: the test process itself. Generated code can open
sockets, read your home directory, and delete files — the sandbox constrains
what the *agent* writes, not what the *tests* do once pytest imports them.
Phase 4 moves execution into Docker. Until then, only point this at a
throwaway repository.

## Setup

Runs on a **local model via Ollama**: no API key, no account, no cost.

1. Install [Ollama](https://ollama.com/download) and pull the model:

   ```bash
   ollama pull qwen2.5-coder:7b
   ```

2. Install the Python dependencies and copy the config:

   ```bash
   .venv/Scripts/python.exe -m pip install -r requirements.txt
   cp .env.example .env
   ```

The defaults in `.env.example` work as-is. The provider is chosen entirely by
`.env` (`LLM_PROVIDER` / `LLM_MODEL`) via LangChain's `init_chat_model`, so
switching to a hosted provider later is a config change, not a code change.

### Two Ollama settings that matter

- **`OLLAMA_NUM_CTX=16384`.** Ollama defaults to a 4096-token context window and
  silently truncates the *start* of anything longer. The Coder's prompt (plan
  plus full file contents) exceeds that easily, and when it does the model
  loses its instructions and returns confident nonsense. This is not tuning;
  without it the agent quietly breaks.
- **`OLLAMA_REQUEST_TIMEOUT=300`.** A hard ceiling on one generation, so a model
  that degenerates into a repeating loop fails instead of hanging forever.

### Model choice

`qwen2.5-coder:7b` is code-tuned and reliable with JSON-schema structured
output; at ~4.7 GB it runs fully on an 8 GB GPU. General-purpose small models
are a false economy here -- during development `llama3.2:3b` looped
`License, Disclaimer, Copyright...` into an unbounded array for six minutes
instead of producing a plan.

## Run

```bash
.venv/Scripts/python.exe -m app.main "Add a divide() function to calculator.py and add tests for division by zero."
```

Expect roughly 1-3 minutes on local hardware: four LLM calls at ~60-100 tok/s,
plus a one-off pause the first time a new JSON schema is compiled into a
sampling grammar.

Useful flags:

- `--dry-run` — plan and generate code, write nothing. Always worth doing first.
- `--workspace PATH` — point at a different repository.
- `--log-level DEBUG` — show full test output and tool calls.

Exit code is 0 if the tests passed, 1 if they did not.

Restore the practice repo afterwards:

```bash
git checkout -- workspace/target_repo
```

## Web UI

```bash
.venv/Scripts/python.exe -m app.api
```

Then open <http://127.0.0.1:8005>. The pipeline lights up node by node as the
graph runs (streamed over SSE from `graph.astream(..., stream_mode="updates")`),
and you get the plan, the files the Analyst chose, each proposed change with the
reason for it, the pytest output, and a unified diff of what actually changed on
disk.

"Reset practice repo" restores `workspace/target_repo`, so you can re-run the
same request repeatedly.

### Why the UI is locked down

This server writes files and runs pytest, so it is treated as privileged:

- **Binds to 127.0.0.1 only.** Never expose it on a network.
- **The workspace is fixed server-side.** The browser cannot choose which
  directory the agent writes to. If it could, any page you happen to have open
  could turn this into an arbitrary file-write API and defeat the sandbox
  entirely. There is a test asserting a `workspace` field in the request body is
  ignored.
- **Cross-origin requests are rejected.** A local server with side effects is
  reachable by any website you visit, so the `Origin` header is checked.
- **There is no "run a command" endpoint.** The only commands it runs are the
  Tester's pytest invocation and a fixed `git checkout` for the reset button.

One further honesty note: in a dry run, pytest exercises the *unmodified* repo,
because nothing was written. A green tick there says nothing about the proposed
changes, so the UI says so explicitly rather than letting you read it as success.

## The agent's own tests

```bash
.venv/Scripts/python.exe -m pytest
```

These need no model at all -- not even Ollama. The graph test drives the whole
pipeline with a scripted model, so it verifies wiring, file writes and the real
pytest run in seconds.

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
  api.py            FastAPI server + SSE streaming for the UI
  static/           the web UI (single file, no CDN, works offline)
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
- **Phase 4** — Docker sandbox, GitHub PRs, persistent state.
  (FastAPI, streaming and the web UI landed early — see above.)
