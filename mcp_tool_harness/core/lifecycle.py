"""Tool lifecycle transitions and the data-plane call gate.

Only ``enabled`` tools run for everyone. ``canary`` tools run for a listed
tenant or principal. Every other state stops before MCP.
"""

from __future__ import annotations

from typing import Any, Mapping

from .models import ToolLifecycle, parse_tool_lifecycle
from .security import policy_matches_tool


ALLOWED_TRANSITIONS: dict[ToolLifecycle, frozenset[ToolLifecycle]] = {
    ToolLifecycle.DISCOVERED: frozenset({ToolLifecycle.SCHEMA_REVIEW}),
    ToolLifecycle.SCHEMA_REVIEW: frozenset({ToolLifecycle.POLICY_BOUND}),
    ToolLifecycle.POLICY_BOUND: frozenset({ToolLifecycle.CANARY, ToolLifecycle.ENABLED}),
    ToolLifecycle.CANARY: frozenset({ToolLifecycle.ENABLED, ToolLifecycle.RETIRED}),
    ToolLifecycle.ENABLED: frozenset({ToolLifecycle.CANARY, ToolLifecycle.RETIRED}),
    ToolLifecycle.RETIRED: frozenset({ToolLifecycle.DISCOVERED}),
}


def transition_allowed(current: ToolLifecycle, target: ToolLifecycle) -> bool:
    return target in ALLOWED_TRANSITIONS.get(current, frozenset())


def resolve_lifecycle(tool: Any) -> ToolLifecycle:
    """Historical records and objects without the field stay callable."""

    if tool is None or not hasattr(tool, "lifecycle"):
        return ToolLifecycle.ENABLED
    return parse_tool_lifecycle(getattr(tool, "lifecycle"))


def tool_has_matching_policy(policies: Any, tool: Any) -> bool:
    server_id = getattr(tool, "server_id", None)
    tool_name = str(getattr(tool, "name", "") or getattr(tool, "tool_name", ""))
    for policy in policies:
        if policy_matches_tool(policy, server_id=server_id, tool_name=tool_name):
            return True
    return False


def call_block_code(tool: Any, context: Any) -> str | None:
    """Return a denial code when this caller must not reach MCP."""

    lifecycle = resolve_lifecycle(tool)
    if lifecycle is ToolLifecycle.ENABLED:
        return None
    if lifecycle is ToolLifecycle.CANARY and _canary_allows(tool, context):
        return None
    if lifecycle is ToolLifecycle.CANARY:
        return "CANARY_DENIED"
    return "LIFECYCLE_DENIED"


def call_block_message(code: str) -> str:
    if code == "CANARY_DENIED":
        return "tool is in canary and the caller is not listed"
    return "tool lifecycle does not allow invocation"


def _canary_allows(tool: Any, context: Any) -> bool:
    metadata = getattr(tool, "metadata", None) or {}
    if not isinstance(metadata, Mapping):
        return False
    tenants = _string_members(metadata.get("canary_tenants"))
    principals = _string_members(metadata.get("canary_principals"))
    tenant_id = getattr(context, "tenant_id", None)
    principal = getattr(context, "principal", None)
    if tenant_id is not None and str(tenant_id) in tenants:
        return True
    if principal is not None and str(principal) in principals:
        return True
    return False


def _string_members(value: Any) -> set[str]:
    if isinstance(value, str) or value is None:
        return set()
    if isinstance(value, (list, tuple, set, frozenset)):
        return {str(item) for item in value if str(item).strip()}
    return set()
