"""API tests, including the security properties the UI depends on."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from app import api
from app.schemas import CodeChanges, FileChange, Plan, PlanStep, RelevantFiles
from app.graph.workflow import NODE_SEQUENCE
from conftest import ScriptedLLM
from test_workflow import DIVIDE_IMPL, DIVIDE_TESTS


@pytest.fixture
def client(monkeypatch, sandbox):
    """A client whose agent is wired to a temp repo and a scripted model."""
    llm = ScriptedLLM(
        {
            Plan: Plan(
                summary="Add divide().",
                steps=[PlanStep(description="Add divide()", rationale="asked")],
            ),
            RelevantFiles: RelevantFiles(
                reasoning="the module and its tests",
                paths=["calculator.py", "test_calculator.py"],
            ),
            CodeChanges: CodeChanges(
                summary="Added divide().",
                changes=[
                    FileChange(path="calculator.py", reason="add divide", content=DIVIDE_IMPL),
                    FileChange(path="test_calculator.py", reason="cover it", content=DIVIDE_TESTS),
                ],
            ),
        }
    )
    monkeypatch.setattr(api, "_workspace", lambda: sandbox)
    monkeypatch.setattr(api, "get_llm", lambda: llm)
    monkeypatch.setattr(api, "check_provider_ready", lambda: None)
    return TestClient(api.app)


def sse_events(response) -> list[dict]:
    return [
        json.loads(line[6:])
        for line in response.text.splitlines()
        if line.startswith("data: ")
    ]


# --- status ---------------------------------------------------------------


def test_status_reports_configuration(client):
    body = client.get("/api/status").json()
    assert body["nodes"] == NODE_SEQUENCE
    assert "calculator.py" in body["files"]
    assert body["provider_ready"] is True


def test_index_is_served(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "Autonomous Coding Agent" in response.text


# --- security -------------------------------------------------------------


def test_cross_origin_requests_are_rejected(client):
    response = client.post(
        "/api/run",
        json={"request": "do something"},
        headers={"Origin": "https://evil.example"},
    )
    assert response.status_code == 403


def test_same_origin_is_allowed(client):
    response = client.get("/api/status", headers={"Origin": "http://localhost:8005"})
    assert response.status_code == 200


def test_client_cannot_choose_the_workspace(client, sandbox, tmp_path):
    """An extra `workspace` field must be ignored, not honoured."""
    outside = tmp_path / "outside"
    outside.mkdir()
    response = client.post(
        "/api/run", json={"request": "add divide", "workspace": str(outside)}
    )
    assert response.status_code == 200
    assert list(outside.iterdir()) == []
    assert "def divide" in sandbox.read_file("calculator.py")


def test_file_endpoint_refuses_traversal(client):
    assert client.get("/api/file", params={"path": "../../secrets.txt"}).status_code == 400
    assert client.get("/api/file", params={"path": "calculator.py"}).status_code == 200


def test_empty_request_is_rejected(client):
    assert client.post("/api/run", json={"request": ""}).status_code == 422


# --- running --------------------------------------------------------------


def test_run_streams_every_node_then_done(client):
    events = sse_events(client.post("/api/run", json={"request": "add divide"}))
    kinds = [e["type"] for e in events]
    assert kinds[0] == "start"
    assert kinds[-1] == "done"
    assert [e["node"] for e in events if e["type"] == "node"] == [
        "planner",
        "analyst",
        "coder",
        "validator",
        "tester",
        "reviewer",
        "finalize",
    ]
    done = events[-1]
    assert done["iterations"] == 0
    assert done["review_approved"] is True
    assert done["final_response"].startswith("SUCCESS")


def test_run_reports_passing_tests_and_a_diff(client):
    events = sse_events(client.post("/api/run", json={"request": "add divide"}))
    done = events[-1]
    assert done["tests_passed"] is True

    paths = {d["path"] for d in done["diffs"]}
    assert paths == {"calculator.py", "test_calculator.py"}
    diff = next(d for d in done["diffs"] if d["path"] == "calculator.py")
    assert diff["status"] == "modified"
    assert "+        raise ZeroDivisionError" in diff["diff"]


def test_node_payloads_are_json_serialisable(client):
    events = sse_events(client.post("/api/run", json={"request": "add divide"}))
    planner = next(e for e in events if e.get("node") == "planner")
    assert planner["update"]["plan"]["summary"] == "Add divide()."

    tester = next(e for e in events if e.get("node") == "tester")
    assert tester["update"]["test_result"]["exit_code"] == 0


def test_dry_run_writes_nothing(client, sandbox):
    before = sandbox.read_file("calculator.py")
    events = sse_events(
        client.post("/api/run", json={"request": "add divide", "dry_run": True})
    )
    coder = next(e for e in events if e.get("node") == "coder")
    assert coder["update"]["files_modified"] == []
    assert sandbox.read_file("calculator.py") == before
    assert events[-1]["diffs"] == []
    # ...but the proposed change is still shown, clearly separated.
    proposed = {d["path"] for d in events[-1]["proposed_diffs"]}
    assert proposed == {"calculator.py", "test_calculator.py"}
    assert "tester" not in [e.get("node") for e in events]
