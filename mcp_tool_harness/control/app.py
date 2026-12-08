"""Authenticated control plane for catalog, policy, and approval writes."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import os
from dataclasses import fields, replace
from datetime import datetime, timezone
from html import escape
from typing import Any, Mapping

from mcp_tool_harness.config import ConfigLoadError, HarnessConfig, resolve_sqlite_path
from mcp_tool_harness.core.audit import create_default_audit_logger
from mcp_tool_harness.core.lifecycle import resolve_lifecycle, tool_has_matching_policy, transition_allowed
from mcp_tool_harness.core.models import (
    ApprovalTask,
    ToolCallContext,
    ToolLifecycle,
    ToolPolicy,
    ToolServer,
    ToolServerStatus,
    ToolSpec,
    parse_tool_lifecycle,
    utc_now,
)
from mcp_tool_harness.storage.sqlite_store import (
    PolicySnapshotMissing,
    SqliteApprovalRepository,
    SqliteGovernanceStore,
    SqlitePolicyRepository,
    SqliteToolRepository,
    SqliteToolServerRepository,
)

try:
    from fastapi import FastAPI, HTTPException, Request
    from fastapi.responses import HTMLResponse, JSONResponse
except ModuleNotFoundError as exc:  # pragma: no cover - depends on the environment.
    FastAPI = None  # type: ignore[assignment]
    HTTPException = None  # type: ignore[assignment]
    Request = None  # type: ignore[assignment]
    HTMLResponse = None  # type: ignore[assignment]
    JSONResponse = None  # type: ignore[assignment]
    _FASTAPI_IMPORT_ERROR: ModuleNotFoundError | None = exc
else:  # pragma: no cover - exercised when FastAPI is installed.
    _FASTAPI_IMPORT_ERROR = None


CONTROL_TOKEN_ENV = "MCP_TOOL_HARNESS_CONTROL_TOKEN"
_UNAUTHORIZED = {"detail": {"code": "unauthorized", "message": "unauthorized"}}


def create_control_app(
    config: HarnessConfig,
    *,
    base_dir: str | None = None,
    store: SqliteGovernanceStore | None = None,
    audit: Any | None = None,
) -> Any:
    """Build the control-plane FastAPI app.

    Every route requires ``Authorization: Bearer`` matching
    ``MCP_TOOL_HARNESS_CONTROL_TOKEN``. The token is not written to the audit
    sink, logs, or error bodies.
    """

    _require_fastapi()
    path = resolve_sqlite_path(config, base_dir=base_dir)
    if path is None:
        raise ConfigLoadError("control plane requires state.sqlite_path")
    catalog = store if store is not None else SqliteGovernanceStore(path)
    audit_logger = audit if audit is not None else create_default_audit_logger()
    servers = SqliteToolServerRepository(catalog)
    tools = SqliteToolRepository(catalog)
    policies = SqlitePolicyRepository(catalog)
    approvals = SqliteApprovalRepository(catalog)
    app = FastAPI(title="MCP Tool Harness Control Plane", version="0.2.1")
    app.state.store = catalog
    app.state.audit = audit_logger

    @app.middleware("http")
    async def require_bearer(request: Request, call_next: Any) -> Any:
        if not _bearer_authorized(request.headers.get("authorization")):
            return JSONResponse(status_code=401, content=_UNAUTHORIZED)
        return await call_next(request)

    @app.post("/servers")
    async def register_server(body: dict[str, Any]) -> dict[str, Any]:
        server = _parse(lambda: _server_from_body(body))
        existing = await servers.get(server.server_id)
        if existing is not None and existing.endpoint != server.endpoint:
            _conflict("server_conflict", "server_id already points to a different endpoint")
        saved = await servers.save(server)
        return {"server": saved.to_dict(), "revision": catalog.read_revision()}

    @app.post("/servers/{server_id}/enable")
    async def enable_server(server_id: str) -> dict[str, Any]:
        saved = await _set_server_status(servers, server_id, ToolServerStatus.ACTIVE)
        return {"server": saved.to_dict(), "revision": catalog.read_revision()}

    @app.post("/servers/{server_id}/disable")
    async def disable_server(server_id: str) -> dict[str, Any]:
        saved = await _set_server_status(servers, server_id, ToolServerStatus.DISABLED)
        return {"server": saved.to_dict(), "revision": catalog.read_revision()}

    @app.post("/tools")
    async def register_tool(body: dict[str, Any]) -> dict[str, Any]:
        spec = _parse(lambda: _tool_from_body(body))
        existing = await tools.get_by_identity(spec.server_id, spec.name, spec.version)
        if existing is not None and existing.schema_hash != spec.schema_hash:
            _conflict(
                "schema_conflict",
                "tool identity already exists with a different schema_hash",
            )
        if existing is not None:
            return {"tool": existing.to_dict(), "revision": catalog.read_revision()}
        saved = await tools.save(spec)
        return {"tool": saved.to_dict(), "revision": catalog.read_revision()}

    @app.post("/tools/{tool_id}/lifecycle")
    async def change_lifecycle(tool_id: str, body: dict[str, Any]) -> dict[str, Any]:
        existing = await tools.get(tool_id)
        if existing is None:
            _not_found(f"tool_id {tool_id!r} is not registered")
        target = _parse(lambda: parse_tool_lifecycle(_required_text(body, "to")))
        _assert_schema_unchanged(body, existing)
        current = resolve_lifecycle(existing)
        if not transition_allowed(current, target):
            _conflict(
                "lifecycle_conflict",
                f"cannot transition lifecycle from {current.value} to {target.value}",
            )
        if target is ToolLifecycle.POLICY_BOUND:
            listed = await policies.list_policies(enabled=True)
            if not tool_has_matching_policy(listed, existing):
                _conflict(
                    "lifecycle_conflict",
                    "schema_review requires a matching policy before policy_bound",
                )
        metadata = dict(existing.metadata)
        if target is ToolLifecycle.CANARY:
            metadata["canary_tenants"] = _parse(
                lambda: _string_list(body.get("canary_tenants", []), "canary_tenants")
            )
            metadata["canary_principals"] = _parse(
                lambda: _string_list(body.get("canary_principals", []), "canary_principals")
            )
        updated = replace(existing, lifecycle=target, metadata=metadata, updated_at=utc_now())
        if updated.schema_hash != existing.schema_hash:
            _conflict("lifecycle_conflict", "schema_hash must stay unchanged")
        saved = await tools.save(updated)
        await _audit_lifecycle(audit_logger, saved, previous=current)
        return {"tool": saved.to_dict(), "revision": catalog.read_revision()}

    @app.post("/policies")
    async def publish_policy(body: dict[str, Any]) -> dict[str, Any]:
        policy = _parse(lambda: _policy_from_body(body))
        saved, revision = await asyncio.to_thread(catalog.publish_policy, policy)
        return {"policy": saved.to_dict(), "revision": revision}

    @app.post("/policies/rollback")
    async def rollback_policies() -> dict[str, Any]:
        try:
            restored, revision = await asyncio.to_thread(catalog.rollback_policies)
        except PolicySnapshotMissing as exc:
            _conflict("policy_snapshot_missing", str(exc))
        return {
            "policies": [item.to_dict() for item in restored],
            "count": len(restored),
            "revision": revision,
        }

    @app.post("/approvals")
    async def create_approval(body: dict[str, Any]) -> dict[str, Any]:
        task = _parse(lambda: _approval_from_body(body))
        saved = await approvals.save(task)
        return {"approval": saved.to_dict(), "revision": catalog.read_revision()}

    @app.post("/approvals/{approval_id}/approve")
    async def approve(approval_id: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        saved = await _decide(approvals, approval_id, body or {}, approved=True)
        await _audit_decision(audit_logger, saved, action="approve")
        return {"approval": saved.to_dict(), "revision": catalog.read_revision()}

    @app.post("/approvals/{approval_id}/reject")
    async def reject(approval_id: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        saved = await _decide(approvals, approval_id, body or {}, approved=False)
        await _audit_decision(audit_logger, saved, action="reject")
        return {"approval": saved.to_dict(), "revision": catalog.read_revision()}

    @app.get("/tools")
    async def list_tools() -> dict[str, Any]:
        items = await tools.list_tools()
        return {"tools": [item.to_dict() for item in items], "count": len(items)}

    @app.get("/policies")
    async def list_policies() -> dict[str, Any]:
        items = await policies.list_policies()
        return {"policies": [item.to_dict() for item in items], "count": len(items)}

    @app.get("/approvals")
    async def list_approvals(limit: int = 100) -> dict[str, Any]:
        items = await approvals.list_tasks(limit=limit)
        return {"approvals": [item.to_dict() for item in items], "count": len(items)}

    @app.get("/revision")
    async def revision() -> dict[str, int]:
        return {"revision": catalog.read_revision()}

    @app.get("/console", response_class=HTMLResponse)
    async def console() -> Any:
        payload = catalog.read_catalog()
        return HTMLResponse(_console_document(payload))

    return app


def _require_fastapi() -> None:
    if FastAPI is None:
        detail = f": {_FASTAPI_IMPORT_ERROR}" if _FASTAPI_IMPORT_ERROR else ""
        raise RuntimeError(
            "FastAPI is optional for mcp_tool_harness.control. "
            "Install fastapi and uvicorn to use HTTP serving"
            f"{detail}."
        )


def _bearer_authorized(header: str | None) -> bool:
    expected = os.environ.get(CONTROL_TOKEN_ENV)
    if not expected:
        return False
    if header is None:
        return False
    scheme, _, presented = header.partition(" ")
    if scheme.lower() != "bearer" or not presented.strip():
        return False
    return _token_matches(presented.strip(), expected)


def _token_matches(presented: str, expected: str) -> bool:
    presented_hash = hashlib.sha256(presented.encode("utf-8")).digest()
    expected_hash = hashlib.sha256(expected.encode("utf-8")).digest()
    return hmac.compare_digest(presented_hash, expected_hash)


def _parse(factory: Any) -> Any:
    try:
        return factory()
    except (ConfigLoadError, TypeError, ValueError) as exc:
        raise HTTPException(  # type: ignore[misc]
            status_code=400,
            detail={"code": "invalid_request", "message": str(exc)},
        ) from exc


def _conflict(code: str, message: str) -> None:
    raise HTTPException(  # type: ignore[misc]
        status_code=409,
        detail={"code": code, "message": message},
    )


def _not_found(message: str) -> None:
    raise HTTPException(  # type: ignore[misc]
        status_code=404,
        detail={"code": "not_found", "message": message},
    )


async def _set_server_status(
    servers: SqliteToolServerRepository,
    server_id: str,
    status: ToolServerStatus,
) -> ToolServer:
    existing = await servers.get(server_id)
    if existing is None:
        _not_found(f"server_id {server_id!r} is not registered")
    updated = replace(existing, status=status, updated_at=utc_now())
    return await servers.save(updated)


async def _decide(
    approvals: SqliteApprovalRepository,
    approval_id: str,
    body: Mapping[str, Any],
    *,
    approved: bool,
) -> ApprovalTask:
    existing = await approvals.get(approval_id)
    if existing is None:
        _not_found(f"approval_id {approval_id!r} is not registered")
    approver = _parse(lambda: _required_text(body, "approver"))
    if approved:
        existing.approve(approver.strip())
    else:
        existing.reject(approver.strip())
    return await approvals.save(existing)


def _assert_schema_unchanged(body: Mapping[str, Any], tool: ToolSpec) -> None:
    if "schema_hash" in body and str(body["schema_hash"]) != tool.schema_hash:
        _conflict("lifecycle_conflict", "schema_hash must stay unchanged")
    if "input_schema" not in body and "output_schema" not in body:
        return
    input_schema = _schema_mapping(body, "input_schema", tool.input_schema)
    output_schema = _schema_mapping(body, "output_schema", tool.output_schema)
    probe = replace(tool, input_schema=input_schema, output_schema=output_schema)
    if probe.schema_hash != tool.schema_hash:
        _conflict("lifecycle_conflict", "schema_hash must stay unchanged")


def _schema_mapping(body: Mapping[str, Any], name: str, current: Mapping[str, Any]) -> dict[str, Any]:
    if name not in body:
        return dict(current)
    value = body[name]
    if not isinstance(value, Mapping):
        raise HTTPException(  # type: ignore[misc]
            status_code=400,
            detail={"code": "invalid_request", "message": f"{name} must be a mapping"},
        )
    return dict(value)


def _string_list(value: Any, name: str) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError(f"{name} must be a list of strings")
    items: list[str] = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"{name} must be a list of non-empty strings")
        items.append(item)
    return items


def _optional_datetime(body: Mapping[str, Any], name: str) -> datetime | None:
    if name not in body or body.get(name) is None:
        return None
    value = body.get(name)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be an ISO-8601 timestamp")
    text = value.strip()
    if text.endswith("Z"):
        text = f"{text[:-1]}+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise ValueError(f"{name} must be an ISO-8601 timestamp") from exc
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed


async def _audit_lifecycle(audit: Any, tool: ToolSpec, *, previous: ToolLifecycle) -> None:
    logger = getattr(audit, "log", None)
    if logger is None:
        return
    metadata = {
        "tool_id": tool.tool_id,
        "server_id": tool.server_id,
        "tool_name": tool.name,
        "from": previous.value,
        "to": resolve_lifecycle(tool).value,
        "schema_hash": tool.schema_hash,
    }
    await _maybe_await(
        logger(
            "tool_lifecycle",
            actor="control",
            action="transition",
            resource=tool.tool_id,
            outcome="success",
            metadata=metadata,
        )
    )


async def _audit_decision(audit: Any, task: ApprovalTask, *, action: str) -> None:
    logger = getattr(audit, "log", None)
    if logger is None:
        return
    metadata = {
        "approval_id": task.approval_id,
        "status": task.status.value,
        "tool_name": task.context.tool_name,
        "server_id": task.context.server_id,
        "approver": task.approver,
    }
    outcome = "success" if action == "approve" else "denied"
    await _maybe_await(
        logger(
            "approval_decision",
            actor=task.approver or "unknown",
            action=action,
            resource=task.approval_id,
            outcome=outcome,
            metadata=metadata,
        )
    )


def _server_from_body(body: Mapping[str, Any]) -> ToolServer:
    server_id = _required_text(body, "server_id")
    endpoint = _required_text(body, "endpoint")
    status = body.get("status", ToolServerStatus.ACTIVE.value)
    return ToolServer(
        server_id=server_id,
        endpoint=endpoint,
        name=str(body.get("name") or server_id),
        version=str(body.get("version") or "1.0.0"),
        status=ToolServerStatus(str(status)),
        metadata=dict(body.get("metadata") or {}),
    )


def _tool_from_body(body: Mapping[str, Any]) -> ToolSpec:
    return ToolSpec(
        name=_required_text(body, "name"),
        description=_required_text(body, "description"),
        server_id=str(body.get("server_id") or "local"),
        version=str(body.get("version") or "1.0.0"),
        input_schema=dict(body.get("input_schema") or {}),
        output_schema=dict(body.get("output_schema") or {}),
        enabled=bool(body.get("enabled", True)),
        metadata=dict(body.get("metadata") or {}),
    )


def _policy_from_body(body: Mapping[str, Any]) -> ToolPolicy:
    if "tool_name" not in body and "tool" not in body:
        raise ValueError("tool_name is required")
    known = {item.name for item in fields(ToolPolicy)}
    data = {key: value for key, value in body.items() if key in known}
    if "tool" in body and "tool_name" not in data:
        data["tool_name"] = body["tool"]
    return ToolPolicy(**data)


def _approval_from_body(body: Mapping[str, Any]) -> ApprovalTask:
    principal = _required_text(body, "principal")
    tool_name = _required_text(body, "tool_name")
    server_id = body.get("server_id")
    if server_id is not None:
        server_id = str(server_id)
    request_id = str(body.get("request_id") or f"approval_req_{os.urandom(8).hex()}")
    context = ToolCallContext(
        request_id=request_id,
        principal=principal,
        tool_name=tool_name,
        server_id=server_id,
    )
    return ApprovalTask(
        context=context,
        reason=_required_text(body, "reason"),
        requested_by=principal,
        expires_at=_optional_datetime(body, "expires_at"),
    )


def _required_text(body: Mapping[str, Any], name: str) -> str:
    value = body.get(name)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} is required")
    return value.strip()


def _console_document(payload: Mapping[str, Any]) -> str:
    tools = payload["tools"]
    policies = payload["policies"]
    approvals = payload["approvals"]
    rows = [
        ("revision", str(payload["revision"])),
        ("tools", str(len(tools))),
        ("policies", str(len(policies))),
        ("approvals", str(len(approvals))),
    ]
    summary = "".join(f"<li>{escape(label)}: {escape(value)}</li>" for label, value in rows)
    tool_rows = "".join(
        "<li>"
        + escape(f"{tool.server_id}/{tool.name}@{tool.version}")
        + "</li>"
        for tool in tools
    )
    policy_rows = "".join(
        "<li>" + escape(f"{policy.server_id or '*'}:{policy.tool_name}") + "</li>"
        for policy in policies
    )
    approval_rows = "".join(
        "<li>"
        + escape(f"{task.approval_id} {task.status.value} {task.context.tool_name}")
        + "</li>"
        for task in approvals
    )
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>MCP Tool Harness Control Console</title>
</head>
<body>
  <h1>Control plane</h1>
  <p>Read-only view of the shared SQLite catalog. Writes stay on the control API.</p>
  <ul>{summary}</ul>
  <h2>Tools</h2>
  <ul>{tool_rows}</ul>
  <h2>Policies</h2>
  <ul>{policy_rows}</ul>
  <h2>Approvals</h2>
  <ul>{approval_rows}</ul>
</body>
</html>
"""


async def _maybe_await(value: Any) -> Any:
    if hasattr(value, "__await__"):
        return await value
    return value
