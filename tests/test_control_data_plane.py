from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from mcp_tool_harness.config import HarnessConfig, load_yaml_config
from mcp_tool_harness.control.app import create_control_app
from mcp_tool_harness.data_plane import build_data_plane, create_data_app
from mcp_tool_harness.snapshot import SnapshotMissingError
from mcp_tool_harness import __main__ as package_main
from mcp_tool_harness.core.gateway import ToolGateway
from mcp_tool_harness.snapshot import SnapshotRegistry


TOKEN = "super-secret-control-token"


class RecordingClient:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []

    def call_tool(self, name, arguments, **kwargs):
        del kwargs
        self.calls.append((name, dict(arguments)))
        return {"value": arguments.get("n")}


class MemoryAudit:
    def __init__(self) -> None:
        self.events: list[dict] = []

    async def log(self, event_type, *, actor, action, resource, outcome, metadata=None, **kwargs):
        del kwargs
        self.events.append(
            {
                "event_type": event_type,
                "actor": actor,
                "action": action,
                "resource": resource,
                "outcome": outcome,
                "metadata": dict(metadata or {}),
            }
        )
        return True


def _yaml(path: Path, *, interval: int = 30) -> str:
    return f"""
tool_harness:
  version: phase2
  state:
    sqlite_path: {path}
  snapshot:
    poll_interval_seconds: {interval}
"""


def _auth(token: str | None = TOKEN) -> dict[str, str]:
    if token is None:
        return {}
    return {"Authorization": f"Bearer {token}"}


def _control(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, audit: MemoryAudit | None = None):
    database = tmp_path / "harness.sqlite3"
    config = load_yaml_config(_yaml(database))
    monkeypatch.setenv("MCP_TOOL_HARNESS_CONTROL_TOKEN", TOKEN)
    app = create_control_app(config, audit=audit)
    return database, config, app


def _register_tool(client: TestClient, *, schema: dict | None = None, name: str = "coupon.reserve") -> None:
    server = client.post(
        "/servers",
        headers=_auth(),
        json={"server_id": "trade", "endpoint": "memory://trade", "name": "trade"},
    )
    assert server.status_code == 200, server.text
    tool = client.post(
        "/tools",
        headers=_auth(),
        json={
            "server_id": "trade",
            "name": name,
            "description": "Reserve coupon",
            "input_schema": schema or {"type": "object"},
        },
    )
    assert tool.status_code == 200, tool.text


def _publish(client: TestClient, **fields) -> dict:
    body = {"server_id": "trade", "tool_name": "coupon.reserve", "allowed_agents": ["*"], "risk_level": "l0"}
    body.update(fields)
    response = client.post("/policies", headers=_auth(), json=body)
    assert response.status_code == 200, response.text
    return response.json()


def _invoke(client: TestClient, n: int, *, principal: str = "agent-a") -> object:
    return client.post(
        "/tools/trade/coupon.reserve/invoke",
        json={"arguments": {"n": n}, "principal": principal, "request_id": f"req-{n}"},
    )


def test_yaml_state_and_snapshot_are_optional() -> None:
    untouched = load_yaml_config("tool_harness:\n  version: v1\n")
    assert untouched.policies == ()
    assert untouched.state.sqlite_path is None
    assert untouched.snapshot.poll_interval_seconds == 30.0

    configured = load_yaml_config(
        """
        tool_harness:
          state:
            sqlite_path: ./harness.sqlite3
          snapshot:
            poll_interval_seconds: 15
        """
    )
    assert configured.state.sqlite_path == "./harness.sqlite3"
    assert configured.snapshot.poll_interval_seconds == 15.0
    assert configured.policies == ()


def test_control_rejects_missing_and_wrong_tokens(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    database, _config, app = _control(tmp_path, monkeypatch)
    del database
    with TestClient(app) as client:
        missing = client.get("/revision")
        wrong = client.get("/revision", headers=_auth("wrong-token"))
        ok = client.get("/revision", headers=_auth())
    assert missing.status_code == 401
    assert wrong.status_code == 401
    assert TOKEN not in missing.text
    assert TOKEN not in wrong.text
    assert ok.status_code == 200

    monkeypatch.delenv("MCP_TOOL_HARNESS_CONTROL_TOKEN", raising=False)
    with TestClient(app) as client:
        unset = client.get("/revision", headers=_auth())
    assert unset.status_code == 401
    assert TOKEN not in unset.text


def test_schema_conflict_returns_409_without_bumping_revision(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _database, _config, app = _control(tmp_path, monkeypatch)
    with TestClient(app) as client:
        _register_tool(client, schema={"type": "object", "properties": {"sku": {"type": "string"}}})
        before = client.get("/revision", headers=_auth()).json()["revision"]
        conflict = client.post(
            "/tools",
            headers=_auth(),
            json={
                "server_id": "trade",
                "name": "coupon.reserve",
                "description": "Reserve coupon",
                "input_schema": {"type": "object", "properties": {"qty": {"type": "integer"}}},
            },
        )
        after = client.get("/revision", headers=_auth()).json()["revision"]
    assert conflict.status_code == 409
    assert conflict.json()["detail"]["code"] == "schema_conflict"
    assert before == after
    assert TOKEN not in conflict.text


def test_policy_snapshot_is_stale_until_refresh_and_server_disable_stops_calls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    database, config, app = _control(tmp_path, monkeypatch)
    downstream = RecordingClient()
    with TestClient(app) as control:
        _register_tool(control)
        _publish(control, allowed_agents=["agent-a"], risk_level="l0")
        plane = build_data_plane(config, mcp_clients={"trade": downstream})
        with TestClient(plane.app) as data:
            first = _invoke(data, 1)
            assert first.status_code == 200, first.text
            assert downstream.calls == [("coupon.reserve", {"n": 1})]

            _publish(control, allowed_agents=["other-agent"], risk_level="l0")
            stale = _invoke(data, 2)
            assert stale.status_code == 200, stale.text
            assert len(downstream.calls) == 2

            assert plane.refresh() is True
            refreshed = _invoke(data, 3)
            assert refreshed.status_code == 403
            assert len(downstream.calls) == 2

            _publish(control, allowed_agents=["agent-a"], risk_level="l0")
            disabled = control.post("/servers/trade/disable", headers=_auth())
            assert disabled.status_code == 200
            assert plane.refresh() is True
            blocked = _invoke(data, 4)
            assert blocked.status_code == 403
            assert "disabled" in blocked.text
            assert len(downstream.calls) == 2

            reads = {"revision": 0, "catalog": 0}
            original_revision = plane.store.read_revision
            original_catalog = plane.store.read_catalog

            def count_revision() -> int:
                reads["revision"] += 1
                return original_revision()

            def count_catalog() -> dict:
                reads["catalog"] += 1
                return original_catalog()

            plane.store.read_revision = count_revision  # type: ignore[method-assign]
            plane.store.read_catalog = count_catalog  # type: ignore[method-assign]
            assert plane.refresh() is False
            assert reads == {"revision": 1, "catalog": 0}
            _invoke(data, 5)
            assert reads["catalog"] == 0
        plane.close()
    assert database.is_file()


def test_unreadable_store_keeps_the_last_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _database, config, app = _control(tmp_path, monkeypatch)
    downstream = RecordingClient()
    with TestClient(app) as control:
        _register_tool(control)
        _publish(control, allowed_agents=["*"], risk_level="l0")
    plane = build_data_plane(config, mcp_clients={"trade": downstream})
    with TestClient(plane.app) as data:
        assert _invoke(data, 1).status_code == 200
        plane.store.close()
        assert plane.refresh() is False
        again = _invoke(data, 2)
    assert again.status_code == 200, again.text
    assert [item[0] for item in downstream.calls] == ["coupon.reserve", "coupon.reserve"]


def test_missing_snapshot_fails_startup(tmp_path: Path) -> None:
    missing = tmp_path / "absent.sqlite3"
    config = load_yaml_config(_yaml(missing))
    with pytest.raises(SnapshotMissingError, match="snapshot"):
        build_data_plane(config)
    assert not missing.exists()


def test_approval_decisions_are_audited_and_gate_l2_calls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _database, config, _app = _control(tmp_path, monkeypatch)
    audit = MemoryAudit()
    app = create_control_app(config, audit=audit)
    downstream = RecordingClient()
    with TestClient(app) as control:
        _register_tool(control)
        _publish(control, allowed_agents=["*"], risk_level="l2")
        plane = build_data_plane(config, mcp_clients={"trade": downstream})
        with TestClient(plane.app) as data:
            blocked = _invoke(data, 1)
            assert blocked.status_code == 403
            assert downstream.calls == []

            created = control.post(
                "/approvals",
                headers=_auth(),
                json={
                    "principal": "agent-a",
                    "tool_name": "coupon.reserve",
                    "server_id": "trade",
                    "reason": "reserve one coupon",
                },
            )
            assert created.status_code == 200, created.text
            approval_id = created.json()["approval"]["approval_id"]
            approved = control.post(
                f"/approvals/{approval_id}/approve",
                headers=_auth(),
                json={"approver": "lead"},
            )
            assert approved.status_code == 200, approved.text
            assert plane.refresh() is True
            opened = _invoke(data, 2)
            assert opened.status_code == 200, opened.text
            assert downstream.calls == [("coupon.reserve", {"n": 2})]

            rejected = control.post(
                f"/approvals/{approval_id}/reject",
                headers=_auth(),
                json={"approver": "lead"},
            )
            assert rejected.status_code == 200, rejected.text
            assert plane.refresh() is True
            closed = _invoke(data, 3)
            assert closed.status_code == 403
            assert downstream.calls == [("coupon.reserve", {"n": 2})]
        plane.close()

    assert [event["action"] for event in audit.events] == ["approve", "reject"]
    serialized = json.dumps(audit.events)
    assert TOKEN not in serialized
    assert "super-secret" not in serialized


def test_data_plane_console_stays_open_and_control_console_requires_token(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _database, config, app = _control(tmp_path, monkeypatch)
    with TestClient(app) as control:
        _register_tool(control)
        _publish(control)
        hidden = control.get("/console")
        visible = control.get("/console", headers=_auth())
        plane = build_data_plane(config, mcp_clients={"trade": RecordingClient()})
        with TestClient(plane.app) as data:
            console = data.get("/console")
            health = data.get("/health")
        plane.close()
    assert hidden.status_code == 401
    assert visible.status_code == 200
    assert "Control plane" in visible.text
    assert TOKEN not in visible.text
    assert console.status_code == 200
    assert "MCP Tool Harness" in console.text
    assert "authorization" not in console.text.lower()
    assert health.json() == {"status": "ok"}


def test_local_handler_stays_in_the_data_plane_process(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _database, config, app = _control(tmp_path, monkeypatch)
    seen: list[str] = []

    def local_handler(name: str, arguments: dict) -> dict:
        seen.append(name)
        return {"local": arguments["n"]}

    with TestClient(app) as control:
        _register_tool(control)
        _publish(control, risk_level="l0")
    plane = build_data_plane(
        config,
        mcp_clients={},
        local_handlers={"trade": local_handler},
    )
    with TestClient(plane.app) as data:
        response = _invoke(data, 7)
    plane.close()
    assert response.status_code == 200, response.text
    assert response.json()["result"] == {"local": 7}
    assert seen == ["coupon.reserve"]


def test_policy_rollback_restores_the_previous_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _database, config, app = _control(tmp_path, monkeypatch)
    downstream = RecordingClient()
    with TestClient(app) as control:
        _register_tool(control)
        first = _publish(control, allowed_agents=["agent-a"], risk_level="l0")
        second = _publish(control, allowed_agents=["other-agent"], risk_level="l0")
        assert second["revision"] == first["revision"] + 1
        rolled = control.post("/policies/rollback", headers=_auth())
        assert rolled.status_code == 200, rolled.text
        assert rolled.json()["revision"] == second["revision"] + 1
        plane = build_data_plane(config, mcp_clients={"trade": downstream})
        with TestClient(plane.app) as data:
            assert _invoke(data, 1).status_code == 200
        plane.close()
    assert downstream.calls


def test_package_without_role_does_not_serve() -> None:
    with pytest.raises(SystemExit):
        package_main.main([])


def test_fastapi_errors_name_the_component(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("mcp_tool_harness.control.app.FastAPI", None)
    monkeypatch.setattr(
        "mcp_tool_harness.control.app._FASTAPI_IMPORT_ERROR",
        ModuleNotFoundError("No module named 'fastapi'"),
    )
    with pytest.raises(RuntimeError, match="FastAPI is optional for mcp_tool_harness.control"):
        create_control_app(HarnessConfig())

    monkeypatch.setattr("mcp_tool_harness.data_plane.FastAPI", None)
    monkeypatch.setattr(
        "mcp_tool_harness.data_plane._FASTAPI_IMPORT_ERROR",
        ModuleNotFoundError("No module named 'fastapi'"),
    )
    with pytest.raises(RuntimeError, match="FastAPI is optional for mcp_tool_harness data plane"):
        create_data_app(ToolGateway.__new__(ToolGateway), SnapshotRegistry.__new__(SnapshotRegistry))
