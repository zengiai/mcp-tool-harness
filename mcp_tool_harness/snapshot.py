"""In-process catalog snapshot for the data plane.

The hot path reads only this memory copy. A refresh compares the SQLite
revision and reloads rows only when that revision changed. A failed read keeps
the last snapshot.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from time import monotonic
from typing import Any, Callable

from mcp_tool_harness.core.models import (
    ApprovalRequestResult,
    ApprovalStatus,
    ApprovalTask,
    BUSINESS_DOMAINS,
    ToolPolicy,
    ToolServer,
    ToolServerStatus,
    ToolSpec,
)
from mcp_tool_harness.core.registry import ToolNotFoundError
from mcp_tool_harness.storage.sqlite_store import SqliteGovernanceStore


class SnapshotMissingError(RuntimeError):
    """Raised when the data plane cannot load an initial catalog snapshot."""


@dataclass(frozen=True, slots=True)
class CatalogSnapshot:
    """One immutable read of the control-plane catalog."""

    revision: int
    servers: dict[str, ToolServer]
    tools: tuple[ToolSpec, ...]
    policies: tuple[ToolPolicy, ...]
    approvals: tuple[ApprovalTask, ...]

    def server(self, server_id: str) -> ToolServer | None:
        return self.servers.get(server_id)

    def tool_by_identity(self, server_id: str, name: str, version: str) -> ToolSpec | None:
        for tool in self.tools:
            if tool.server_id == server_id and tool.name == name and tool.version == version:
                return tool
        return None

    def tool_by_id(self, tool_id: str) -> ToolSpec | None:
        for tool in self.tools:
            if tool.tool_id == tool_id:
                return tool
        return None


class SnapshotCatalog:
    """TTL-gated view over a SQLite catalog revision."""

    def __init__(
        self,
        store: SqliteGovernanceStore,
        *,
        poll_interval_seconds: float = 30.0,
        clock: Callable[[], float] | None = None,
        domain: str | None = None,
    ) -> None:
        if poll_interval_seconds < 0:
            raise ValueError("poll_interval_seconds must be zero or positive")
        if domain is not None and domain not in BUSINESS_DOMAINS:
            raise ValueError("domain must be trade, payment, or risk")
        self.store = store
        self.poll_interval_seconds = poll_interval_seconds
        self.domain = domain
        self._clock = clock or monotonic
        self._snapshot: CatalogSnapshot | None = None
        self._loaded_at = 0.0

    @property
    def revision(self) -> int | None:
        if self._snapshot is None:
            return None
        return self._snapshot.revision

    def load_initial(self) -> CatalogSnapshot:
        """Read the first snapshot or fail. Later read errors do not call this."""

        try:
            snapshot = self._read()
        except SnapshotMissingError:
            raise
        except Exception as exc:
            raise SnapshotMissingError(
                "data plane catalog snapshot is missing or unreadable"
            ) from exc
        self._install(snapshot)
        return snapshot

    def current(self) -> CatalogSnapshot:
        """Return the memory snapshot. This does not touch SQLite."""

        if self._snapshot is None:
            raise SnapshotMissingError("data plane has no catalog snapshot")
        return self._snapshot

    def refresh(self) -> bool:
        """Compare revision and reload only when it changed.

        Store errors leave the previous snapshot in place and return False.
        """

        if self._snapshot is None:
            raise SnapshotMissingError("data plane has no catalog snapshot")
        try:
            revision = self.store.read_revision()
        except Exception:
            return False
        if revision == self._snapshot.revision:
            self._loaded_at = self._clock()
            return False
        try:
            snapshot = self._read()
        except Exception:
            return False
        changed = snapshot.revision != self._snapshot.revision
        self._install(snapshot)
        return changed

    def poll(self) -> bool:
        """Refresh only after ``poll_interval_seconds`` since the last load."""

        if self._snapshot is None:
            raise SnapshotMissingError("data plane has no catalog snapshot")
        if self._clock() - self._loaded_at < self.poll_interval_seconds:
            return False
        return self.refresh()

    def _install(self, snapshot: CatalogSnapshot) -> None:
        self._snapshot = snapshot
        self._loaded_at = self._clock()

    def _read(self) -> CatalogSnapshot:
        payload = self.store.read_catalog()
        servers = {
            server.server_id: server
            for server in payload["servers"]
        }
        servers, tools = select_domain_catalog(servers, tuple(payload["tools"]), self.domain)
        return CatalogSnapshot(
            revision=int(payload["revision"]),
            servers=servers,
            tools=tools,
            policies=tuple(payload["policies"]),
            approvals=tuple(payload["approvals"]),
        )


class SnapshotRegistry:
    """Registry read API backed by ``SnapshotCatalog.current()``."""

    def __init__(self, catalog: SnapshotCatalog) -> None:
        self._catalog = catalog

    async def get_server(self, server_id: str) -> ToolServer | None:
        server = self._catalog.current().server(server_id)
        return deepcopy(server) if server is not None else None

    async def get_tool(self, tool_id: str) -> ToolSpec:
        tool = self._catalog.current().tool_by_id(tool_id)
        if tool is None:
            raise ToolNotFoundError(f"tool_id {tool_id!r} is not registered")
        return deepcopy(tool)

    async def get_tool_by_identity(
        self,
        server_id: str,
        name: str,
        version: str = "1.0.0",
    ) -> ToolSpec:
        tool = self._catalog.current().tool_by_identity(server_id, name, version)
        if tool is None:
            raise ToolNotFoundError(
                f"tool {server_id!r}/{name!r}@{version!r} is not registered"
            )
        return deepcopy(tool)

    async def list_tools(
        self,
        server_id: str | None = None,
        enabled: bool | None = None,
    ) -> list[ToolSpec]:
        tools = self._catalog.current().tools
        if server_id is not None:
            tools = tuple(item for item in tools if item.server_id == server_id)
        if enabled is not None:
            tools = tuple(item for item in tools if item.enabled is enabled)
        return [deepcopy(item) for item in tools]

    async def list_policies(
        self,
        server_id: str | None = None,
        tool_name: str | None = None,
        enabled: bool | None = None,
    ) -> list[ToolPolicy]:
        policies = self._catalog.current().policies
        if server_id is not None:
            policies = tuple(
                item
                for item in policies
                if item.server_id is None or item.server_id == server_id
            )
        if tool_name is not None:
            policies = tuple(
                item
                for item in policies
                if item.tool_name == "*" or item.tool_name == tool_name
            )
        if enabled is not None:
            policies = tuple(item for item in policies if item.enabled is enabled)
        return [deepcopy(item) for item in policies]

    async def register_server(self, server: ToolServer) -> ToolServer:
        del server
        raise RuntimeError("data plane catalog snapshot is read-only")

    async def register_tool(self, spec: ToolSpec, policy: ToolPolicy | None = None) -> ToolSpec:
        del spec, policy
        raise RuntimeError("data plane catalog snapshot is read-only")

    async def register_policy(self, policy: ToolPolicy) -> ToolPolicy:
        del policy
        raise RuntimeError("data plane catalog snapshot is read-only")


class SnapshotApprovalCenter:
    """Open the approval gate from the in-memory approval snapshot.

    An approved task only lets the call continue. It does not commit a
    downstream business transaction. A rejected task stays closed. A pending
    task is not a rejection and must not run the tool.
    """

    def __init__(self, catalog: SnapshotCatalog) -> None:
        self._catalog = catalog

    async def request_approval(
        self,
        context: Any,
        tool: Any,
        args: Any,
        decision: Any,
    ) -> bool | ApprovalRequestResult:
        del args, decision
        snapshot = self._catalog.current()
        server_id = getattr(tool, "server_id", None) or getattr(context, "server_id", None)
        tool_name = getattr(tool, "name", None) or getattr(context, "tool_name", None)
        principal = getattr(context, "principal", None)
        match: ApprovalTask | None = None
        for task in snapshot.approvals:
            if task.context.tool_name != tool_name:
                continue
            task_server = task.context.server_id
            if task_server not in (None, server_id) and server_id not in (None, task_server):
                continue
            requester = task.requested_by or task.context.principal
            if principal is not None and requester != principal:
                continue
            match = task
        if match is None or match.status is ApprovalStatus.REJECTED:
            return False
        if match.status is ApprovalStatus.APPROVED:
            return True
        if match.status is ApprovalStatus.PENDING:
            return ApprovalRequestResult(
                pending=True,
                expires_at=match.expires_at,
                approval_id=match.approval_id,
            )
        return False


def select_domain_catalog(
    servers: dict[str, ToolServer],
    tools: tuple[ToolSpec, ...],
    domain: str | None,
) -> tuple[dict[str, ToolServer], tuple[ToolSpec, ...]]:
    """Keep tools for one business domain.

    A missing ``metadata.domain`` stays visible on every data plane. Tools
    tagged with another domain are dropped, and a server is dropped only when
    every tool it had was dropped.
    """

    if domain is None:
        return servers, tools
    kept: list[ToolSpec] = []
    tools_by_server: dict[str, list[ToolSpec]] = {}
    for tool in tools:
        tools_by_server.setdefault(tool.server_id, []).append(tool)
        marker = tool.metadata.get("domain") if isinstance(tool.metadata, dict) else None
        if not isinstance(marker, str) or not marker.strip() or marker == domain:
            kept.append(tool)
    visible_servers = {tool.server_id for tool in kept}
    dropped_servers = {
        server_id
        for server_id, server_tools in tools_by_server.items()
        if server_tools and server_id not in visible_servers
    }
    kept_servers = {
        server_id: server
        for server_id, server in servers.items()
        if server_id not in dropped_servers
    }
    return kept_servers, tuple(kept)


def server_is_active(snapshot: CatalogSnapshot, server_id: str | None) -> bool:
    if not server_id:
        return False
    server = snapshot.server(server_id)
    return server is not None and server.status is ToolServerStatus.ACTIVE
