# Autonomous Coding Agent

A LangGraph agent that takes a plain-English development request, inspects a
local repository, plans a change, writes the code, validates and tests it, and
**repairs its own mistakes** until the tests pass and a reviewer approves.

**Status: Phase 3 (self-correcting, multi-step).** Debug loop, static
validation, search/replace edits, step-by-step implementation, repo map and
code review are in. Docker sandbox is not yet.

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
  Tester builds the `pytest` invocation itself. Static checks (`ast` +
  pyflakes) analyse code without executing it.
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

A simple request takes 1-3 minutes on local hardware. A complex one takes
longer: one Coder call per plan step, plus a Debugger and Coder call for each
repair round, plus the review.

A more complex request, to see the multi-step plan and the repair loop work:

```bash
.venv/Scripts/python.exe -m app.main --diff "Add a Calculator class to calculator.py that wraps the existing functions and records a history of (operation, args, result). Add history(), undo() (IndexError when empty) and clear(), with thorough tests in test_calculator_class.py."
```

Useful flags:

- `--dry-run` — plan, generate and statically validate code, write nothing.
  Prints the proposed diff. Always worth doing first.
- `--diff` — print the full diff of everything the agent changed.
- `--max-iterations N` — repair rounds before giving up (default 3).
- `--no-review` — skip the LLM code review.
- `--single-pass` — implement the whole plan in one Coder call (faster, less
  reliable on big changes).
- `--workspace PATH` — point at a different repository.
- `--log-level DEBUG` — show full test output and tool calls.

Exit code is 0 if the tests passed (for `--dry-run`: if the code validated),
1 if not.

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
and you get the plan, the files the Analyst chose, each Coder pass (full files
or search/replace edits), static validation results, the pytest output, each
Debugger diagnosis and repair round, the code review, and a unified diff of
what actually changed on disk.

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

In a dry run nothing is written, so pytest is **not run** (it could only test
the unmodified repo). The generated code is still statically validated and
reviewed, and the UI shows it as a clearly labelled *proposed* diff.

## The agent's own tests

```bash
.venv/Scripts/python.exe -m pytest
```

These need no model at all -- not even Ollama. The graph tests drive the whole
pipeline with a scripted model (which can script "fail, then succeed"), so they
verify wiring, the repair loop and its termination, edits, file writes and the
real pytest run in seconds. They copy `tests/fixtures/target_repo`, never
`workspace/target_repo`, so they do not depend on what you last asked the agent
to do.

## Architecture

```
START -> planner -> analyst -> coder -> validator --ok--> tester --pass--> reviewer --approved--> finalize -> END
                                 ^          |                |                |
                                 |        fail             fail       changes requested
                                 |          v                v                |
                                 +------ debugger <----------+                |
                                 +--------------------------------------------+
```

Every loop passes through a node that increments `iteration`, and every route
into a loop checks it against `MAX_ITERATIONS`, so the graph always ends.
Routing decisions are made only from booleans produced by deterministic nodes,
never from the model's opinion of its own work.

| Node | Does | LLM? |
|---|---|---|
| `planner` | request + repo map -> ordered steps, each naming its files | yes |
| `analyst` | picks the files that matter (always including the ones the plan edits) | yes |
| `coder` | implements the plan **one step per call**, via full files or search/replace edits | yes |
| `validator` | `ast` parse + pyflakes undefined names + failed edits | **no** |
| `tester` | runs pytest, records exit code / stdout / stderr | **no** |
| `debugger` | reads the failure and current code, names the root cause, tells the Coder how to fix it | yes |
| `reviewer` | checks the passing diff against the request; can send the Coder back | yes |
| `finalize` | plain summary of the outcome | **no** |

What makes it handle complex code:

- **Repo map.** The Planner and Analyst see every class and function signature
  (extracted with `ast`), not just file names, so they can find where things
  belong in a repository too large to read.
- **Step-by-step coding.** A multi-step plan is implemented one step per LLM
  call, each seeing the files as the previous step left them. Many small,
  focused generations beat one huge one, especially on a local model.
- **Search/replace edits.** Existing files are changed with exact-match anchors
  instead of being rewritten, so a 500-line file costs a few lines of output.
  Anchors must match exactly one place; trailing-whitespace and indentation
  drift are recovered, ambiguity is an error.
- **Static validation before tests.** Syntax errors, undefined names, and
  *cross-file* breakage (a function another file imports was deleted or
  renamed) are caught in milliseconds with a precise `file:line`. For a
  deleted definition the message includes its original source, so the fix is
  "put this back".
- **In-step self-correction.** If one step's answer breaks code that was
  correct before, it is discarded and retried once with the exact errors,
  before the mistake can cascade into later steps.
- **Deterministic auto-fixes.** A missing import of a well-known module
  (`pytest`, `math`, `os`, ...) is added automatically; edits sent for a new
  file become its content; repair passes ask for full rewrites of small broken
  files instead of more fragile edits. Steps the planner split per-method are
  merged back into one call per file.
- **Debugger.** A separate diagnosis step between failure and fix, so the
  Coder fixes root causes instead of patching the last traceback line.
- **Reviewer.** Passing tests the agent wrote itself are not proof; the
  Reviewer checks the diff against the request for missed requirements and
  tests that cannot fail. Its JSON lists issues *before* the verdict, and the
  issue list (not the verdict) decides, because small models otherwise say
  "approved" and then describe defects.
- **Token cap.** `OLLAMA_NUM_PREDICT` ends a generation that has degenerated
  into a repetition loop, which the request timeout cannot do.

Measured on a real run (`qwen2.5-coder:7b`, local): "add a Calculator class
with history/undo/clear plus thorough tests" -> 2 plan steps, 2 repair rounds,
11 passing tests, about 2 minutes. Earlier versions of this pipeline failed
the same request. A non-coding model (`qwen3-vl:8b`) still fails it: it
degenerates into hundreds of repeated lines. Model choice matters most.
- **Context budget.** Files that do not fit in `MAX_CONTEXT_CHARS` are shown
  as an outline rather than silently truncated.

```
app/
  api.py            FastAPI server + SSE streaming for the UI
  static/           the web UI (single file, no CDN, works offline)
  config.py         provider-agnostic LLM construction, settings
  schemas.py        Pydantic models for structured LLM output
  graph/
    state.py        the TypedDict that flows through the graph (+ reducers)
    routing.py      conditional edges and loop bounds
    workflow.py     graph assembly and dependency injection
  agents/           one node per file (+ common.py helpers)
  tools/
    filesystem.py   the sandbox -- the only place paths are validated
    terminal.py     subprocess execution, no shell
    editing.py      search/replace edits with unique anchors
    static_checks.py  ast + pyflakes checks
    repomap.py      ast outline of the repository
    diffing.py      unified diffs without git
  prompts/          static system prompts as .txt
workspace/target_repo/   the only directory the agent may modify
tests/fixtures/target_repo/   pristine copy used by the agent's own tests
```

## Roadmap

- ~~**Phase 2** — conditional routing, debugger, bounded retry loop.~~ Done.
- ~~**Phase 3** — reviewer, diffs.~~ Done, plus search/replace edits, static
  validation, repo map and step-by-step coding.
- **Next** — human approval checkpoint (`interrupt` before the Coder, using
  the `checkpointer` parameter `build_workflow` already accepts), Docker
  sandbox for test execution, GitHub PRs.
