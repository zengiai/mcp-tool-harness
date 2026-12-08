"""Ports for audit, metrics, and the approval center."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Mapping, Protocol

from mcp_tool_harness.core.audit import AuditSink

if TYPE_CHECKING:
    from mcp_tool_harness.core.models import PolicyDecision, ToolCallContext


class MetricsRecorder(Protocol):
    async def record_tool_call(self, tool_name: str, status: str, latency_ms: int | float) -> None:
        ...


class ApprovalCenter(Protocol):
    """Approval hook already called by ``core.gateway.ToolGateway``.

    The gateway awaits the result when it is awaitable. ``True`` or an object
    whose ``approved`` attribute is true allows the call. Anything else,
    including a missing center, denies it.
    """

    def request_approval(
        self,
        context: ToolCallContext,
        tool: Any,
        args: Mapping[str, Any],
        decision: PolicyDecision,
    ) -> Any:
        ...


__all__ = [
    "ApprovalCenter",
    "AuditSink",
    "MetricsRecorder",
]
