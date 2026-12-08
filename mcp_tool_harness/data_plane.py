"""Data-plane process: serve tool calls from a local catalog snapshot.

Local functions and stdio MCP clients live only in this process. Remote MCP
still leaves through ``MCPClient`` created here. The hot path does not read
SQLite; ``SnapshotCatalog.refresh`` compares the revision on the poll interval.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import threading
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mcp_tool_harness.config import HarnessConfig, create_mcp_client, resolve_sqlite_path
from mcp_tool_harness.config.yaml_config import ConfigLoadError
from mcp_tool_harness.core.audit import create_default_audit_logger
from mcp_tool_harness.core.gateway import ToolGateway
from mcp_tool_harness.core.gateway import ToolNotFoundError as GatewayToolNotFoundError
from mcp_tool_harness.core.models import ToolCallContext, ToolCallStatus
from mcp_tool_harness.core.registry import ToolNotFoundError as RegistryToolNotFoundError
from mcp_tool_harness.core.security import PolicyAwareSecurity
from mcp_tool_harness.mcp import DEFAULT_PROTOCOL_VERSION
from mcp_tool_harness.runtime.circuit_breaker import CircuitBreakerRegistry
from mcp_tool_harness.runtime.idempotency import InMemoryIdempotencyStore
from mcp_tool_harness.runtime.limiter import PolicyAwareRateLimiter
from mcp_tool_harness.server import api as server_api
from mcp_tool_harness.snapshot import (
    SnapshotApprovalCenter,
    SnapshotCatalog,
    SnapshotMissingError,
    SnapshotRegistry,
    server_is_active,
)
from mcp_tool_harness.storage.sqlite_store import SqliteGovernanceStore

try:
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import HTMLResponse, Response
except ModuleNotFoundError as exc:  # pragma: no cover - depends on the environment.
    FastAPI = None  # type: ignore[assignment]
    HTTPException = None  # type: ignore[assignment]
    HTMLResponse = None  # type: ignore[assignment]
    Response = None  # type: ignore[assignment]
    _FASTAPI_IMPORT_ERROR: ModuleNotFoundError | None = exc
else:  # pragma: no cover - exercised when FastAPI is installed.
    _FASTAPI_IMPORT_ERROR = None


class ServerDisabledError(RuntimeError):
    """Raised when a snapshot says the MCP server must not be called."""

    def __init__(self, server_id: str) -> None:
        self.server_id = server_id
        super().__init__(f"MCP server {server_id!r} is disabled")


class DataPlaneRouter:
    """Route one call to an in-process function or MCP client.

    This is the same sidecar-or-remote choice the process already makes.
    It is not a separate scheduler. Disabled servers are refused before either
    path runs.
    """

    def __init__(
        self,
        catalog: SnapshotCatalog,
        clients: Mapping[str, Any] | None = None,
        local_handlers: Mapping[str, Callable[..., Any]] | None = None,
    ) -> None:
        self._catalog = catalog
        self._clients = dict(clients or {})
        self._local_handlers = dict(local_handlers or {})

    @property
    def clients(self) -> Mapping[str, Any]:
        return dict(self._clients)

    def call_tool(
        self,
        name: str,
        arguments: Mapping[str, Any] | None = None,
        *,
        tool_spec: Any | None = None,
        context: Any | None = None,
    ) -> Any:
        server_id = getattr(tool_spec, "server_id", None)
        tool_name = name
        if server_id is None and "/" in name:
            server_id, tool_name = name.split("/", 1)
        if not server_is_active(self._catalog.current(), None if server_id is None else str(server_id)):
            raise ServerDisabledError(str(server_id))
        server_key = str(server_id)
        payload = dict(arguments or {})
        handler = self._local_handlers.get(server_key)
        if handler is not None:
            return handler(tool_name, payload)
        client = self._clients.get(server_key)
        if client is None:
            raise ConfigLoadError(f"no in-process MCP client for server_id {server_key!r}")
        return _call_client(client, tool_name, payload, tool_spec=tool_spec, context=context)


@dataclass
class DataPlane:
    """One data-plane process: core gateway, snapshot, and HTTP app."""

    app: Any
    gateway: ToolGateway
    catalog: SnapshotCatalog
    router: DataPlaneRouter
    store: SqliteGovernanceStore

    def refresh(self) -> bool:
        return self.catalog.refresh()

    def close(self) -> None:
        self.store.close()
        for client in self.router.clients.values():
            closer = getattr(client, "close", None)
            if closer is not None:
                closer()


def build_data_plane(
    config: HarnessConfig,
    *,
    base_dir: str | Path | None = None,
    mcp_clients: Mapping[str, Any] | None = None,
    local_handlers: Mapping[str, Callable[..., Any]] | None = None,
    audit: Any | None = None,
    clock: Callable[[], float] | None = None,
) -> DataPlane:
    """Load one snapshot and assemble ``core.gateway.ToolGateway``.

    ``mcp_clients`` and ``local_handlers`` stay inside this process. When they
    are omitted, MCP clients are built from the YAML ``mcp_servers`` list.
    """

    path = _require_snapshot_path(config, base_dir=base_dir)
    store = SqliteGovernanceStore(path)
    catalog = SnapshotCatalog(
        store,
        poll_interval_seconds=config.snapshot.poll_interval_seconds,
        clock=clock,
        domain=config.domain,
    )
    try:
        catalog.load_initial()
    except Exception:
        store.close()
        raise
    clients = dict(mcp_clients) if mcp_clients is not None else _clients_from_config(config)
    router = DataPlaneRouter(catalog, clients, local_handlers)
    registry = SnapshotRegistry(catalog)
    security = PolicyAwareSecurity(registry)
    gateway = ToolGateway(
        registry=registry,
        security=security,
        mcp_client=router,
        approval_center=SnapshotApprovalCenter(catalog),
        limiter=PolicyAwareRateLimiter(security=security),
        circuit_breaker=CircuitBreakerRegistry(),
        idempotency_store=InMemoryIdempotencyStore(),
        audit=audit if audit is not None else create_default_audit_logger(),
    )
    try:
        app = create_data_app(gateway, registry)
    except Exception:
        store.close()
        raise
    return DataPlane(app=app, gateway=gateway, catalog=catalog, router=router, store=store)


def create_data_app(gateway: ToolGateway, registry: SnapshotRegistry) -> Any:
    """HTTP call surface shared with the existing server, without control auth."""

    _require_fastapi("mcp_tool_harness data plane")
    app = FastAPI(title="MCP Tool Harness Data Plane", version="0.2.1")
    console_gateway = _ConsoleGateway(registry)

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/tools")
    async def list_tools() -> dict[str, Any]:
        tools = await registry.list_tools()
        return {"tools": [item.to_dict() for item in tools], "count": len(tools)}

    @app.post("/tools/{tool_name:path}/invoke")
    async def invoke_tool(tool_name: str, body: dict[str, Any]) -> Any:
        try:
            result = await gateway.invoke(
                tool_name,
                body.get("arguments") or {},
                _call_context(tool_name, body),
            )
        except (GatewayToolNotFoundError, RegistryToolNotFoundError) as exc:
            raise HTTPException(  # type: ignore[misc]
                status_code=404,
                detail={
                    "status": "denied",
                    "tool_name": tool_name,
                    "result": None,
                    "error": str(exc),
                    "error_code": "ToolNotFoundError",
                    "approval_id": None,
                    "cached": False,
                },
            ) from exc
        payload = _invoke_payload(tool_name, result)
        status_code = _http_status(result)
        if status_code != 200:
            raise HTTPException(status_code=status_code, detail=payload)  # type: ignore[misc]
        return payload

    @app.post("/mcp", response_model=None)
    async def mcp_json_rpc(message: dict[str, Any]) -> Any:
        result = await _handle_json_rpc(gateway, registry, message)
        if result is None:
            return Response(status_code=202)
        return result

    @app.get("/console", response_class=HTMLResponse)
    async def console() -> Any:
        return HTMLResponse(server_api._console_html())  # type: ignore[misc]

    @app.get("/console/assets/{asset_name}")
    async def console_asset(asset_name: str) -> Any:
        return server_api._console_asset_response(asset_name)

    @app.get("/console/api/tools")
    async def console_tools() -> dict[str, Any]:
        return await server_api._console_tools_payload(console_gateway)

    @app.get("/console/api/chains")
    async def console_chains(limit: int = 200) -> dict[str, Any]:
        return await asyncio.to_thread(server_api._console_chains_payload, limit=limit)

    @app.get("/console/api/chains/{chain_id:path}")
    async def console_chain_detail(chain_id: str, limit: int = 1_000) -> dict[str, Any]:
        return await asyncio.to_thread(
            server_api._console_chain_detail_payload,
            chain_id,
            limit=limit,
        )

    @app.get("/console/api/metrics")
    async def console_metrics(limit: int = 1_000) -> dict[str, Any]:
        return await asyncio.to_thread(server_api._console_metrics_payload, limit=limit)

    return app


def start_snapshot_poller(plane: DataPlane, stop: threading.Event) -> threading.Thread:
    """Poll revision on the configured interval until ``stop`` is set."""

    interval = plane.catalog.poll_interval_seconds

    def _loop() -> None:
        wait = interval if interval > 0 else 0.05
        while not stop.wait(wait):
            try:
                plane.refresh()
            except Exception:
                continue

    thread = threading.Thread(target=_loop, name="catalog-snapshot-poll", daemon=True)
    thread.start()
    return thread


def _require_snapshot_path(config: HarnessConfig, *, base_dir: str | Path | None) -> Path:
    path = resolve_sqlite_path(config, base_dir=base_dir)
    if path is None:
        raise SnapshotMissingError(
            "data plane catalog snapshot is missing: state.sqlite_path is not configured"
        )
    if not path.is_file():
        raise SnapshotMissingError(f"data plane catalog snapshot is missing: {path}")
    return path


def _clients_from_config(config: HarnessConfig) -> dict[str, Any]:
    clients: dict[str, Any] = {}
    for server in config.mcp_servers:
        clients[server.server_id] = create_mcp_client(server)
    return clients


def _require_fastapi(component: str) -> None:
    if FastAPI is None:
        detail = f": {_FASTAPI_IMPORT_ERROR}" if _FASTAPI_IMPORT_ERROR else ""
        raise RuntimeError(
            f"FastAPI is optional for {component}. "
            "Install fastapi and uvicorn to use HTTP serving"
            f"{detail}."
        )


def _call_client(
    client: Any,
    tool_name: str,
    arguments: Mapping[str, Any],
    *,
    tool_spec: Any | None,
    context: Any | None,
) -> Any:
    caller = client.call_tool
    parameters = inspect.signature(caller).parameters
    kwargs: dict[str, Any] = {}
    if "tool_spec" in parameters:
        kwargs["tool_spec"] = tool_spec
    if "context" in parameters:
        kwargs["context"] = context
    return caller(tool_name, dict(arguments), **kwargs)


def _call_context(tool_name: str, body: Mapping[str, Any]) -> ToolCallContext:
    request_id = body.get("request_id") or f"req_{uuid.uuid4().hex}"
    principal = body.get("principal") or "anonymous"
    if not isinstance(principal, str):
        principal = str(principal.get("subject") or principal.get("id") or "anonymous")
    # Policy lookup prefers context.tool_name. Keep the server prefix on the
    # gateway lookup string, and store the real tool name here.
    server_id = body.get("server_id") if isinstance(body.get("server_id"), str) else None
    resolved_name = tool_name
    if server_id is None and "/" in tool_name:
        server_id, resolved_name = tool_name.split("/", 1)
    metadata = body.get("metadata") if isinstance(body.get("metadata"), Mapping) else {}
    return ToolCallContext(
        request_id=str(request_id),
        principal=principal,
        tool_name=resolved_name,
        server_id=server_id,
        tenant_id=body.get("tenant_id") if isinstance(body.get("tenant_id"), str) else None,
        trace_id=body.get("trace_id") if isinstance(body.get("trace_id"), str) else None,
        idempotency_key=body.get("idempotency_key") if isinstance(body.get("idempotency_key"), str) else None,
        metadata=dict(metadata),
    )


def _invoke_payload(tool_name: str, result: Any) -> dict[str, Any]:
    status = getattr(getattr(result, "status", None), "value", None) or "failed"
    return {
        "status": "success" if getattr(result, "success", False) else status,
        "tool_name": tool_name,
        "result": getattr(result, "output", None),
        "error": getattr(result, "error_message", None),
        "error_code": getattr(result, "error_code", None),
        "approval_id": None,
        "cached": bool((getattr(result, "metadata", None) or {}).get("cached")),
        "request_id": getattr(result, "request_id", None),
    }


def _http_status(result: Any) -> int:
    status = getattr(result, "status", None)
    error_code = str(getattr(result, "error_code", "") or "")
    if status is ToolCallStatus.SUCCEEDED:
        return 200
    if status is ToolCallStatus.DENIED or error_code == "ServerDisabledError":
        return 403
    if status is ToolCallStatus.RATE_LIMITED:
        return 429
    if status is ToolCallStatus.CIRCUIT_OPEN:
        return 503
    if status is ToolCallStatus.PENDING_APPROVAL:
        return 202
    if "ToolNotFound" in error_code:
        return 404
    if error_code == "TOOL_TIMEOUT":
        return 504
    return 500


class _ConsoleGateway:
    def __init__(self, registry: SnapshotRegistry) -> None:
        self.registry = registry

    async def list_tools(self) -> list[Any]:
        return await self.registry.list_tools()


async def _handle_json_rpc(
    gateway: ToolGateway,
    registry: SnapshotRegistry,
    message: Mapping[str, Any],
) -> dict[str, Any] | None:
    request_id = message.get("id")
    method = message.get("method")
    if "id" not in message:
        return None
    try:
        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": request_id,
                "result": {
                    "protocolVersion": DEFAULT_PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "mcp-tool-harness", "version": "0.2.1"},
                },
            }
        if method == "ping":
            return {"jsonrpc": "2.0", "id": request_id, "result": {}}
        if method == "tools/list":
            tools = await registry.list_tools()
            return {
                "jsonrpc": "2.0",
                "id": request_id,
                "result": {"tools": [_mcp_tool(item.to_dict()) for item in tools]},
            }
        if method == "tools/call":
            params = dict(message.get("params") or {})
            name = str(params["name"])
            result = await gateway.invoke(
                name,
                params.get("arguments") or {},
                _call_context(name, params),
            )
            if not result.success:
                return _json_rpc_error(request_id, -32000, result.error_message or "tool call failed")
            return {
                "jsonrpc": "2.0",
                "id": request_id,
                "result": {
                    "content": [
                        {
                            "type": "text",
                            "text": json.dumps(result.output, ensure_ascii=False, default=str),
                        }
                    ],
                    "structuredContent": result.output,
                    "cached": bool(result.metadata.get("cached")),
                },
            }
        return _json_rpc_error(request_id, -32601, f"unknown method '{method}'")
    except KeyError as exc:
        return _json_rpc_error(request_id, -32602, f"missing required parameter: {exc}")


def _mcp_tool(item: Mapping[str, Any]) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "name": item.get("name"),
        "description": item.get("description") or "",
        "inputSchema": item.get("input_schema") or {"type": "object", "properties": {}},
    }
    if item.get("output_schema"):
        payload["outputSchema"] = item["output_schema"]
    return payload


def _json_rpc_error(request_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}}
