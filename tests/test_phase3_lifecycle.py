from __future__ import annotations

import json
import sqlite3
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from mcp_tool_harness.config import ConfigLoadError, load_yaml_config
from mcp_tool_harness.control.app import create_control_app
from mcp_tool_harness.core.gateway import ToolGateway as CoreToolGateway
from mcp_tool_harness.core.models import (
    ApprovalRequestResult,
    RiskLevel,
    ToolCallContext,
    ToolCallStatus,
    ToolPolicy,
    ToolResult,
    ToolSpec,
    utc_now,
)
from mcp_tool_harness.core.registry import Registry
from mcp_tool_harness.core.security import PolicyAwareSecurity
from mcp_tool_harness.data_plane import build_data_plane
from mcp_tool_harness.server import ApprovalPolicy, ApprovalRequiredError, ToolGateway, create_app
from mcp_tool_harness.server.core_bridge import translate_tool_result


TOKEN = "super-secret-control-token"


class RecordingClient:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []

    def call_tool(self, name, arguments, **kwargs):
        del kwargs
        self.calls.append((name, dict(arguments)))
        return {"value": arguments.get("n", name)}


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


def _yaml(path: Path, *, domain: str | None = None) -> str:
    lines = ["tool_harness:"]
    if domain is not None:
        lines.append(f"  domain: {domain}")
    lines.extend(
        [
            "  state:",
            f"    sqlite_path: {path}",
            "  snapshot:",
            "    poll_interval_seconds: 30",
        ]
    )
    return "\n".join(lines) + "\n"


def _auth() -> dict[str, str]:
    return {"Authorization": f"Bearer {TOKEN}"}


def _control(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, audit: MemoryAudit | None = None):
    database = tmp_path / "harness.sqlite3"
    config = load_yaml_config(_yaml(database))
    monkeypatch.setenv("MCP_TOOL_HARNESS_CONTROL_TOKEN", TOKEN)
    app = create_control_app(config, audit=audit or MemoryAudit())
    return database, config, app


def _register(
    client: TestClient,
    *,
    server_id: str,
    name: str,
    description: str,
    metadata: dict | None = None,
) -> dict:
    server = client.post(
        "/servers",
        headers=_auth(),
        json={"server_id": server_id, "endpoint": f"memory://{server_id}", "name": server_id},
    )
    assert server.status_code == 200, server.text
    tool = client.post(
        "/tools",
        headers=_auth(),
        json={
            "server_id": server_id,
            "name": name,
            "description": description,
            "input_schema": {"type": "object"},
            "metadata": metadata or {},
        },
    )
    assert tool.status_code == 200, tool.text
    return tool.json()["tool"]


def _publish(client: TestClient, **fields) -> dict:
    body = {"allowed_agents": ["*"], "risk_level": "l0"}
    body.update(fields)
    response = client.post("/policies", headers=_auth(), json=body)
    assert response.status_code == 200, response.text
    return response.json()


def _move(client: TestClient, tool_id: str, target: str, **extra) -> object:
    return client.post(
        f"/tools/{tool_id}/lifecycle",
        headers=_auth(),
        json={"to": target, **extra},
    )


def _stored(client: TestClient, tool_id: str) -> dict:
    payload = client.get("/tools", headers=_auth()).json()
    for item in payload["tools"]:
        if item["tool_id"] == tool_id:
            return item
    raise AssertionError(f"missing tool {tool_id}")


def _invoke(
    client: TestClient,
    tool_name: str,
    *,
    principal: str = "agent-a",
    tenant_id: str | None = None,
    n: int = 1,
) -> object:
    body: dict = {
        "arguments": {"n": n},
        "principal": principal,
        "request_id": f"req-{tool_name}-{principal}-{tenant_id}-{n}",
    }
    if tenant_id is not None:
        body["tenant_id"] = tenant_id
    return client.post(f"/tools/{tool_name}/invoke", json=body)


def test_illegal_lifecycle_transition_keeps_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _database, _config, app = _control(tmp_path, monkeypatch)
    with TestClient(app) as client:
        tool = _register(client, server_id="trade", name="coupon.reserve", description="Reserve coupon")
        before = client.get("/revision", headers=_auth()).json()["revision"]
        denied = _move(client, tool["tool_id"], "discovered")
        after = client.get("/revision", headers=_auth()).json()["revision"]
        stored = _stored(client, tool["tool_id"])
    assert denied.status_code == 409
    assert denied.json()["detail"]["code"] == "lifecycle_conflict"
    assert before == after
    assert stored["lifecycle"] == "enabled"
    assert stored["schema_hash"] == tool["schema_hash"]


def test_schema_review_requires_a_matching_policy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _database, _config, app = _control(tmp_path, monkeypatch)
    with TestClient(app) as client:
        tool = _register(client, server_id="trade", name="coupon.reserve", description="Reserve coupon")
        for target in ("retired", "discovered", "schema_review"):
            moved = _move(client, tool["tool_id"], target)
            assert moved.status_code == 200, moved.text
        _publish(client, server_id="trade", tool_name="other.tool", risk_level="l0")
        before = client.get("/revision", headers=_auth()).json()["revision"]
        blocked = _move(client, tool["tool_id"], "policy_bound", schema_hash="different-hash")
        after = client.get("/revision", headers=_auth()).json()["revision"]
        stored = _stored(client, tool["tool_id"])
        assert blocked.status_code == 409
        assert before == after
        assert stored["lifecycle"] == "schema_review"
        assert stored["schema_hash"] == tool["schema_hash"]

        missing_policy = _move(client, tool["tool_id"], "policy_bound")
        still = _stored(client, tool["tool_id"])
        assert missing_policy.status_code == 409
        assert "matching policy" in missing_policy.text
        assert still["lifecycle"] == "schema_review"
        assert client.get("/revision", headers=_auth()).json()["revision"] == after

        _publish(client, server_id="trade", tool_name="coupon.reserve", risk_level="l0")
        bound = _move(client, tool["tool_id"], "policy_bound")
        assert bound.status_code == 200, bound.text
        assert bound.json()["tool"]["lifecycle"] == "policy_bound"
        assert bound.json()["tool"]["schema_hash"] == tool["schema_hash"]
        assert bound.json()["revision"] == after + 2


def test_canary_allows_only_listed_callers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    database, config, _app = _control(tmp_path, monkeypatch)
    del database
    audit = MemoryAudit()
    app = create_control_app(config, audit=audit)
    downstream = RecordingClient()
    with TestClient(app) as client:
        tool = _register(client, server_id="trade", name="coupon.reserve", description="Reserve coupon")
        _publish(client, server_id="trade", tool_name="coupon.reserve", risk_level="l0")
        plane = build_data_plane(config, mcp_clients={"trade": downstream})
        with TestClient(plane.app) as data:
            before = client.get("/revision", headers=_auth()).json()["revision"]
            moved = _move(
                client,
                tool["tool_id"],
                "canary",
                canary_tenants=["tenant-a"],
                canary_principals=["agent-canary"],
            )
            assert moved.status_code == 200, moved.text
            assert moved.json()["revision"] == before + 1
            assert moved.json()["tool"]["metadata"]["canary_tenants"] == ["tenant-a"]
            assert moved.json()["tool"]["metadata"]["canary_principals"] == ["agent-canary"]

            stale = _invoke(data, "trade/coupon.reserve", tenant_id="tenant-b", n=1)
            assert stale.status_code == 200, stale.text
            assert len(downstream.calls) == 1

            assert plane.refresh() is True
            allowed = _invoke(data, "trade/coupon.reserve", tenant_id="tenant-a", n=2)
            assert allowed.status_code == 200, allowed.text
            blocked = _invoke(data, "trade/coupon.reserve", tenant_id="tenant-b", principal="agent-b", n=3)
            assert blocked.status_code == 403
            assert blocked.json()["detail"]["error_code"] == "CANARY_DENIED"
            assert len(downstream.calls) == 2
            listed_principal = _invoke(
                data,
                "trade/coupon.reserve",
                tenant_id="tenant-z",
                principal="agent-canary",
                n=4,
            )
            assert listed_principal.status_code == 200, listed_principal.text
            assert [item[0] for item in downstream.calls] == ["coupon.reserve"] * 3
        plane.close()
    serialized = json.dumps(audit.events)
    assert any(event["action"] == "transition" for event in audit.events)
    assert TOKEN not in serialized


def test_retired_tool_does_not_call_mcp(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _database, config, app = _control(tmp_path, monkeypatch)
    downstream = RecordingClient()
    with TestClient(app) as client:
        tool = _register(client, server_id="trade", name="coupon.reserve", description="Reserve coupon")
        _publish(client, server_id="trade", tool_name="coupon.reserve", risk_level="l0")
        plane = build_data_plane(config, mcp_clients={"trade": downstream})
        with TestClient(plane.app) as data:
            assert _invoke(data, "trade/coupon.reserve", n=1).status_code == 200
            retired = _move(client, tool["tool_id"], "retired")
            assert retired.status_code == 200, retired.text
            assert plane.refresh() is True
            blocked = _invoke(data, "trade/coupon.reserve", n=2)
            assert blocked.status_code == 403
            assert blocked.json()["detail"]["error_code"] == "LIFECYCLE_DENIED"
            assert downstream.calls == [("coupon.reserve", {"n": 1})]
        plane.close()


def test_domain_planes_do_not_call_other_domain_tools(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    database, _config, app = _control(tmp_path, monkeypatch)
    with TestClient(app) as client:
        _register(
            client,
            server_id="trade",
            name="coupon.reserve",
            description="Reserve coupon",
            metadata={"domain": "trade"},
        )
        _register(
            client,
            server_id="payment",
            name="charge",
            description="Charge card",
            metadata={"domain": "payment"},
        )
        _register(client, server_id="shared", name="ping", description="Ping")
        _publish(client, server_id="trade", tool_name="coupon.reserve")
        _publish(client, server_id="payment", tool_name="charge")
        _publish(client, server_id="shared", tool_name="ping")

    trade_clients = {"trade": RecordingClient(), "payment": RecordingClient(), "shared": RecordingClient()}
    payment_clients = {"trade": RecordingClient(), "payment": RecordingClient(), "shared": RecordingClient()}
    trade_plane = build_data_plane(load_yaml_config(_yaml(database, domain="trade")), mcp_clients=trade_clients)
    payment_plane = build_data_plane(
        load_yaml_config(_yaml(database, domain="payment")),
        mcp_clients=payment_clients,
    )
    try:
        assert "payment" not in trade_plane.catalog.current().servers
        assert "trade" not in payment_plane.catalog.current().servers
        assert "shared" in trade_plane.catalog.current().servers
        trade_names = {tool.name for tool in trade_plane.catalog.current().tools}
        payment_names = {tool.name for tool in payment_plane.catalog.current().tools}
        assert trade_names == {"coupon.reserve", "ping"}
        assert payment_names == {"charge", "ping"}

        with TestClient(trade_plane.app) as trade_data, TestClient(payment_plane.app) as payment_data:
            assert _invoke(trade_data, "trade/coupon.reserve", n=1).status_code == 200
            foreign = _invoke(trade_data, "payment/charge", n=2)
            assert foreign.status_code == 404
            assert trade_clients["payment"].calls == []
            assert trade_clients["trade"].calls == [("coupon.reserve", {"n": 1})]

            assert _invoke(payment_data, "payment/charge", n=3).status_code == 200
            foreign_trade = _invoke(payment_data, "trade/coupon.reserve", n=4)
            assert foreign_trade.status_code == 404
            assert payment_clients["trade"].calls == []
            assert payment_clients["payment"].calls == [("charge", {"n": 3})]

            assert _invoke(trade_data, "shared/ping", n=5).status_code == 200
            assert _invoke(payment_data, "shared/ping", n=6).status_code == 200
    finally:
        trade_plane.close()
        payment_plane.close()


def test_omitted_domain_sees_every_tool(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bare = load_yaml_config("tool_harness:\n  version: v1\n")
    assert bare.domain is None
    with pytest.raises(ConfigLoadError, match="domain"):
        load_yaml_config("tool_harness:\n  domain: billing\n")

    database, config, app = _control(tmp_path, monkeypatch)
    with TestClient(app) as client:
        _register(
            client,
            server_id="trade",
            name="coupon.reserve",
            description="Reserve coupon",
            metadata={"domain": "trade"},
        )
        _register(
            client,
            server_id="payment",
            name="charge",
            description="Charge card",
            metadata={"domain": "payment"},
        )
        _publish(client, server_id="trade", tool_name="coupon.reserve")
        _publish(client, server_id="payment", tool_name="charge")
    downstream = {"trade": RecordingClient(), "payment": RecordingClient()}
    plane = build_data_plane(config, mcp_clients=downstream)
    try:
        names = {tool.name for tool in plane.catalog.current().tools}
        assert names == {"coupon.reserve", "charge"}
        with TestClient(plane.app) as data:
            assert _invoke(data, "payment/charge", n=1).status_code == 200
        assert downstream["payment"].calls == [("charge", {"n": 1})]
    finally:
        plane.close()


def test_pending_approval_does_not_call_mcp(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _database, config, app = _control(tmp_path, monkeypatch)
    downstream = RecordingClient()
    with TestClient(app) as client:
        _register(client, server_id="trade", name="coupon.reserve", description="Reserve coupon")
        _publish(
            client,
            server_id="trade",
            tool_name="coupon.reserve",
            risk_level="l2",
            timeout_ms=2_000,
        )
        plane = build_data_plane(config, mcp_clients={"trade": downstream})
        with TestClient(plane.app) as data:
            missing = _invoke(data, "trade/coupon.reserve", n=1)
            assert missing.status_code == 403
            assert missing.json()["detail"]["error_code"] == "APPROVAL_REJECTED"
            assert downstream.calls == []

            expires_at = (datetime.now(timezone.utc) + timedelta(seconds=3)).isoformat()
            created = client.post(
                "/approvals",
                headers=_auth(),
                json={
                    "principal": "agent-a",
                    "tool_name": "coupon.reserve",
                    "server_id": "trade",
                    "reason": "reserve one coupon",
                    "expires_at": expires_at,
                },
            )
            assert created.status_code == 200, created.text
            assert plane.refresh() is True
            started = time.perf_counter()
            pending = _invoke(data, "trade/coupon.reserve", n=2)
            elapsed = time.perf_counter() - started
            assert pending.status_code == 202
            assert pending.json()["detail"]["status"] == "pending_approval"
            assert pending.json()["detail"]["error_code"] == "APPROVAL_PENDING"
            assert downstream.calls == []
            assert elapsed < 1.0

            approval_id = created.json()["approval"]["approval_id"]
            rejected = client.post(
                f"/approvals/{approval_id}/reject",
                headers=_auth(),
                json={"approver": "lead"},
            )
            assert rejected.status_code == 200, rejected.text
            assert plane.refresh() is True
            closed = _invoke(data, "trade/coupon.reserve", n=3)
            assert closed.status_code == 403
            assert closed.json()["detail"]["error_code"] == "APPROVAL_REJECTED"
            assert downstream.calls == []
        plane.close()


def test_legacy_tool_without_lifecycle_stays_callable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    database, config, app = _control(tmp_path, monkeypatch)
    with TestClient(app) as client:
        tool = _register(client, server_id="trade", name="coupon.reserve", description="Reserve coupon")
        _publish(client, server_id="trade", tool_name="coupon.reserve")
    connection = sqlite3.connect(database)
    row = connection.execute(
        "SELECT payload FROM tools WHERE tool_id = ?",
        (tool["tool_id"],),
    ).fetchone()
    payload = json.loads(row[0])
    assert payload["lifecycle"] == "enabled"
    del payload["lifecycle"]
    connection.execute(
        "UPDATE tools SET payload = ? WHERE tool_id = ?",
        (json.dumps(payload), tool["tool_id"]),
    )
    connection.commit()
    connection.close()

    downstream = RecordingClient()
    plane = build_data_plane(config, mcp_clients={"trade": downstream})
    try:
        loaded = plane.catalog.current().tool_by_id(tool["tool_id"])
        assert loaded is not None
        assert loaded.lifecycle.value == "enabled"
        with TestClient(plane.app) as data:
            assert _invoke(data, "trade/coupon.reserve", n=1).status_code == 200
        assert downstream.calls == [("coupon.reserve", {"n": 1})]
    finally:
        plane.close()


@pytest.mark.asyncio
async def test_pending_inside_timeout_budget_does_not_call_mcp() -> None:
    registry = Registry()
    await registry.register_tool(
        ToolSpec(name="coupon.reserve", description="Reserve coupon"),
        policy=ToolPolicy(
            tool_name="coupon.reserve",
            allowed_agents=frozenset({"*"}),
            risk_level=RiskLevel.L2,
            timeout_ms=5_000,
        ),
    )

    class PendingCenter:
        async def request_approval(self, *_args, **_kwargs):
            return ApprovalRequestResult(pending=True, expires_at=utc_now() + timedelta(seconds=1.5))

    class BoomClient:
        def call_tool(self, *_args, **_kwargs):
            raise AssertionError("MCP must not be called")

    gateway = CoreToolGateway(
        registry=registry,
        security=PolicyAwareSecurity(registry),
        mcp_client=BoomClient(),
        approval_center=PendingCenter(),
    )
    started = time.perf_counter()
    result = await gateway.invoke(
        "coupon.reserve",
        {},
        ToolCallContext(request_id="pending-budget", principal="agent-a", tool_name="coupon.reserve"),
    )
    assert time.perf_counter() - started < 0.6
    assert result.status is ToolCallStatus.PENDING_APPROVAL
    assert result.error_code == "APPROVAL_PENDING"


def test_zero_config_pending_approval_still_raises() -> None:
    called = {"value": False}

    def refund(order_id: str) -> dict[str, str]:
        called["value"] = True
        return {"order_id": order_id}

    gateway = ToolGateway(
        approval_policy=ApprovalPolicy(
            approval_required_tools=("payment.refund",),
            approval_id_factory=lambda: "approval-001",
        ),
        default_rate_limit_per_minute=None,
    )
    gateway.register_tool("payment.refund", refund)
    with pytest.raises(ApprovalRequiredError) as exc:
        gateway.invoke("payment.refund", {"order_id": "O-1"}, principal="agent-a")
    assert exc.value.approval_id == "approval-001"
    assert called["value"] is False

    app = create_app(gateway)
    with TestClient(app) as client:
        response = client.post(
            "/tools/payment.refund/invoke",
            json={"arguments": {"order_id": "O-1"}, "principal": "agent-a"},
        )
    assert response.status_code == 202
    assert called["value"] is False


def test_translate_pending_approval_is_approval_required() -> None:
    result = ToolResult.failed(
        request_id="req-pending",
        error_code="APPROVAL_PENDING",
        error_message="approval is pending",
        status=ToolCallStatus.PENDING_APPROVAL,
    )
    with pytest.raises(ApprovalRequiredError, match="approval is pending") as exc:
        translate_tool_result(result, tool_name="coupon.reserve", request_id="req-pending")
    assert exc.value.status_code == 202
