"""Local web API and UI for the coding agent.

Design constraints, all of which are security decisions rather than taste:

- **Binds to 127.0.0.1 only.** This server can write files and run pytest. It is
  a local dev tool, not something to expose on a network.
- **The workspace is fixed server-side.** The browser cannot choose which
  directory the agent writes to. If it could, any page you happen to have open
  could turn this into an arbitrary file-write API, which would defeat the
  sandbox in ``tools/filesystem.py`` entirely.
- **Cross-origin requests are rejected.** A local server with side effects is
  reachable by any website you visit, so we check ``Origin`` and refuse
  anything that is not this host.
- **There is no "run a command" endpoint.** The only command this server runs is
  the pytest invocation the Tester builds, plus a fixed ``git checkout`` for the
  reset button.

Run it with:  python -m app.api
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any, AsyncIterator
from urllib.parse import urlparse

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from app.config import (
    PROJECT_ROOT,
    ProviderNotReadyError,
    check_provider_ready,
    get_llm,
    get_settings,
)
from app.graph.state import initial_state
from app.graph.workflow import NODE_SEQUENCE, build_workflow
from app.logging_setup import setup_logging
from app.tools.diffing import unified_diffs
from app.tools.filesystem import Workspace, WorkspaceError
from app.tools.terminal import run_command

logger = logging.getLogger(__name__)

STATIC_DIR = PROJECT_ROOT / "app" / "static"
ALLOWED_HOSTS = {"127.0.0.1", "localhost", "::1"}

app = FastAPI(title="Autonomous Coding Agent", docs_url=None, redoc_url=None)

# Only one run at a time. Two concurrent runs would write the same files and
# produce a meaningless diff.
_run_lock = asyncio.Lock()


@app.middleware("http")
async def _reject_cross_origin(request: Request, call_next):
    origin = request.headers.get("origin")
    if origin and urlparse(origin).hostname not in ALLOWED_HOSTS:
        logger.warning("Rejected cross-origin request from %s", origin)
        return JSONResponse({"detail": "cross-origin requests are not allowed"}, status_code=403)
    return await call_next(request)


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------


def _jsonable(value: Any) -> Any:
    """Make a graph state update JSON-serialisable (it holds Pydantic models)."""
    if isinstance(value, BaseModel):
        return value.model_dump()
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def _workspace() -> Workspace:
    return Workspace(get_settings().workspace_dir)


def _snapshot(workspace: Workspace) -> dict[str, str]:
    """Contents of every workspace file, so we can diff after the run."""
    snapshot: dict[str, str] = {}
    for path in workspace.list_files():
        try:
            snapshot[path] = workspace.read_file(path)
        except WorkspaceError:
            continue  # unreadable or too large; it simply won't be diffed
    return snapshot


_DICT_REDUCED = {"working_files", "baseline"}


def _merge_update(final: dict[str, Any], update: dict[str, Any]) -> None:
    """Mirror the graph's reducers closely enough for the final summary."""
    for key, value in update.items():
        if key == "baseline":
            final[key] = {**(value or {}), **final.get(key, {})}
        elif key in _DICT_REDUCED:
            final[key] = {**final.get(key, {}), **(value or {})}
        else:
            final[key] = value


def _sse(payload: dict) -> str:
    return f"data: {json.dumps(payload)}\n\n"


# --------------------------------------------------------------------------
# routes
# --------------------------------------------------------------------------


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/status")
async def status() -> dict:
    settings = get_settings()
    ready, detail = True, "ready"
    try:
        check_provider_ready()
    except ProviderNotReadyError as exc:
        ready, detail = False, str(exc)

    try:
        files = _workspace().list_files()
        workspace_error = None
    except WorkspaceError as exc:
        files, workspace_error = [], str(exc)

    return {
        "provider": settings.llm_provider,
        "model": settings.llm_model,
        "workspace": str(settings.workspace_dir),
        "nodes": NODE_SEQUENCE,
        "provider_ready": ready,
        "provider_detail": detail,
        "files": files,
        "workspace_error": workspace_error,
        "running": _run_lock.locked(),
    }


@app.get("/api/file")
async def read_file(path: str) -> dict:
    """Read one workspace file. Path safety is enforced by Workspace, not here."""
    try:
        return {"path": path, "content": _workspace().read_file(path)}
    except WorkspaceError as exc:
        return JSONResponse({"detail": str(exc)}, status_code=400)


class RunRequest(BaseModel):
    # Note there is deliberately no `workspace` field. See the module docstring.
    request: str = Field(min_length=1, max_length=4000)
    dry_run: bool = False


@app.post("/api/run")
async def run(body: RunRequest) -> StreamingResponse:
    if _run_lock.locked():
        return JSONResponse({"detail": "a run is already in progress"}, status_code=409)
    return StreamingResponse(
        _run_events(body),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


async def _run_events(body: RunRequest) -> AsyncIterator[str]:
    async with _run_lock:
        try:
            workspace = _workspace()
            check_provider_ready()
            graph = build_workflow(workspace, llm=get_llm(), dry_run=body.dry_run)
        except (ProviderNotReadyError, WorkspaceError) as exc:
            yield _sse({"type": "error", "message": str(exc)})
            return

        before = _snapshot(workspace)
        yield _sse({"type": "start", "nodes": NODE_SEQUENCE, "dry_run": body.dry_run})

        final: dict[str, Any] = {}
        try:
            async for chunk in graph.astream(
                initial_state(body.request), stream_mode="updates"
            ):
                for node, update in chunk.items():
                    _merge_update(final, update or {})
                    yield _sse(
                        {"type": "node", "node": node, "update": _jsonable(update)}
                    )
        except Exception as exc:  # noqa: BLE001 - surface anything to the browser
            logger.exception("Run failed")
            yield _sse({"type": "error", "message": f"{type(exc).__name__}: {exc}"})
            return

        yield _sse(
            {
                "type": "done",
                "tests_passed": bool(final.get("tests_passed")),
                "validation_passed": bool(final.get("validation_passed")),
                "review_approved": bool(final.get("review_approved")),
                "iterations": final.get("iteration", 0),
                "final_response": final.get("final_response", ""),
                # What actually changed on disk.
                "diffs": unified_diffs(before, _snapshot(workspace)),
                # What the agent produced -- the same as `diffs` on a real
                # run, and the only diff there is on a dry run.
                "proposed_diffs": unified_diffs(
                    final.get("baseline") or {}, final.get("working_files") or {}
                ),
            }
        )


@app.post("/api/reset")
async def reset() -> dict:
    """Restore the practice repo with a fixed git command."""
    if _run_lock.locked():
        return JSONResponse({"detail": "a run is in progress"}, status_code=409)

    workspace_dir = get_settings().workspace_dir.resolve()
    try:
        relative = workspace_dir.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return JSONResponse(
            {"detail": "workspace is outside the project; reset it yourself"},
            status_code=400,
        )

    result = run_command(
        ["git", "-C", str(PROJECT_ROOT), "checkout", "--", relative],
        cwd=PROJECT_ROOT,
        timeout=30,
    )
    return {"ok": result.succeeded, "output": result.combined_output(limit=2000)}


def main() -> None:
    import uvicorn

    setup_logging(get_settings().log_level)
    logger.info("UI at http://127.0.0.1:8005")
    # host is hardcoded: this server writes files and runs tests.
    uvicorn.run(app, host="127.0.0.1", port=8005, log_level="warning")


if __name__ == "__main__":
    main()
