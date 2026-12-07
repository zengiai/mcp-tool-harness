"""Repository ports for the tool catalog, policy, and approval tasks."""

from __future__ import annotations

from typing import Protocol

from mcp_tool_harness.core.models import (
    ApprovalStatus,
    ApprovalTask,
    ToolPolicy,
    ToolServer,
    ToolSpec,
)


class ToolServerRepository(Protocol):
    async def save(self, server: ToolServer) -> ToolServer:
        ...

    async def get(self, server_id: str) -> ToolServer | None:
        ...

    async def list_servers(self) -> list[ToolServer]:
        ...

    async def delete(self, server_id: str) -> bool:
        ...


class ToolRepository(Protocol):
    async def save(self, tool: ToolSpec) -> ToolSpec:
        ...

    async def get(self, tool_id: str) -> ToolSpec | None:
        ...

    async def get_by_identity(
        self,
        server_id: str,
        name: str,
        version: str = "1.0.0",
    ) -> ToolSpec | None:
        ...

    async def list_tools(
        self,
        server_id: str | None = None,
        enabled: bool | None = None,
    ) -> list[ToolSpec]:
        ...

    async def delete(self, tool_id: str) -> bool:
        ...


class PolicyRepository(Protocol):
    async def save(self, policy: ToolPolicy) -> ToolPolicy:
        ...

    async def get(self, policy_id: str) -> ToolPolicy | None:
        ...

    async def list_policies(
        self,
        server_id: str | None = None,
        tool_name: str | None = None,
        enabled: bool | None = None,
    ) -> list[ToolPolicy]:
        ...

    async def delete(self, policy_id: str) -> bool:
        ...


class ApprovalRepository(Protocol):
    async def save(self, task: ApprovalTask) -> ApprovalTask:
        ...

    async def get(self, approval_id: str) -> ApprovalTask | None:
        ...

    async def list_tasks(
        self,
        status: ApprovalStatus | None = None,
        requested_by: str | None = None,
        limit: int = 100,
    ) -> list[ApprovalTask]:
        ...
