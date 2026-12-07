"""Decode stable JSON produced by the domain models.

SQLite stores ``model.to_json()``. Reconstruction goes back through the model
constructors so identity fields and schema hashes stay on the existing rules.
"""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any, Mapping

from mcp_tool_harness.core.models import (
    ApprovalStatus,
    ApprovalTask,
    AuthType,
    DecisionEffect,
    PolicyDecision,
    ToolCallContext,
    ToolCallStatus,
    ToolPolicy,
    ToolProtocol,
    ToolResult,
    ToolServer,
    ToolServerStatus,
    ToolSpec,
)


def tool_server_from_json(payload: str) -> ToolServer:
    return tool_server_from_dict(json.loads(payload))


def tool_spec_from_json(payload: str) -> ToolSpec:
    return tool_spec_from_dict(json.loads(payload))


def tool_policy_from_json(payload: str) -> ToolPolicy:
    return tool_policy_from_dict(json.loads(payload))


def approval_task_from_json(payload: str) -> ApprovalTask:
    return approval_task_from_dict(json.loads(payload))


def tool_result_from_json(payload: str) -> ToolResult:
    return tool_result_from_dict(json.loads(payload))


def tool_server_from_dict(data: Mapping[str, Any]) -> ToolServer:
    payload = dict(data)
    payload["protocol"] = ToolProtocol(payload["protocol"])
    payload["status"] = ToolServerStatus(payload["status"])
    payload["auth_type"] = AuthType(payload["auth_type"])
    payload["capabilities"] = tuple(payload.get("capabilities") or ())
    payload["metadata"] = dict(payload.get("metadata") or {})
    payload["created_at"] = _parse_datetime(payload.get("created_at"))
    payload["updated_at"] = _parse_datetime(payload.get("updated_at"))
    return ToolServer(**payload)


def tool_spec_from_dict(data: Mapping[str, Any]) -> ToolSpec:
    payload = dict(data)
    payload["input_schema"] = dict(payload.get("input_schema") or {})
    payload["output_schema"] = dict(payload.get("output_schema") or {})
    payload["metadata"] = dict(payload.get("metadata") or {})
    payload["registered_at"] = _parse_datetime(payload.get("registered_at"))
    payload["updated_at"] = _parse_datetime(payload.get("updated_at"))
    return ToolSpec(**payload)


def tool_policy_from_dict(data: Mapping[str, Any]) -> ToolPolicy:
    payload = dict(data)
    payload["allowed_principals"] = frozenset(payload.get("allowed_principals") or ())
    payload["denied_principals"] = frozenset(payload.get("denied_principals") or ())
    payload["allowed_agents"] = frozenset(payload.get("allowed_agents") or ())
    payload["denied_agents"] = frozenset(payload.get("denied_agents") or ())
    payload["rate_limits"] = tuple(dict(item) for item in payload.get("rate_limits") or ())
    payload["metadata"] = dict(payload.get("metadata") or {})
    payload["created_at"] = _parse_datetime(payload.get("created_at"))
    payload["updated_at"] = _parse_datetime(payload.get("updated_at"))
    return ToolPolicy(**payload)


def approval_task_from_dict(data: Mapping[str, Any]) -> ApprovalTask:
    payload = dict(data)
    payload["context"] = tool_call_context_from_dict(payload["context"])
    decision = payload.get("decision")
    payload["decision"] = None if decision is None else policy_decision_from_dict(decision)
    payload["status"] = ApprovalStatus(payload["status"])
    payload["expires_at"] = _parse_datetime(payload.get("expires_at"))
    payload["decided_at"] = _parse_datetime(payload.get("decided_at"))
    payload["created_at"] = _parse_datetime(payload.get("created_at"))
    payload["metadata"] = dict(payload.get("metadata") or {})
    return ApprovalTask(**payload)


def tool_call_context_from_dict(data: Mapping[str, Any]) -> ToolCallContext:
    payload = dict(data)
    payload["arguments"] = dict(payload.get("arguments") or {})
    payload["auth_claims"] = dict(payload.get("auth_claims") or {})
    payload["metadata"] = dict(payload.get("metadata") or {})
    payload["deadline_at"] = _parse_datetime(payload.get("deadline_at"))
    payload["created_at"] = _parse_datetime(payload.get("created_at"))
    return ToolCallContext(**payload)


def policy_decision_from_dict(data: Mapping[str, Any]) -> PolicyDecision:
    payload = dict(data)
    payload["effect"] = DecisionEffect(payload["effect"])
    payload["metadata"] = dict(payload.get("metadata") or {})
    payload["decided_at"] = _parse_datetime(payload.get("decided_at"))
    return PolicyDecision(**payload)


def tool_result_from_dict(data: Mapping[str, Any]) -> ToolResult:
    payload = dict(data)
    payload["status"] = ToolCallStatus(payload["status"])
    payload["metadata"] = dict(payload.get("metadata") or {})
    payload["started_at"] = _parse_datetime(payload.get("started_at"))
    payload["finished_at"] = _parse_datetime(payload.get("finished_at"))
    return ToolResult(**payload)


def _parse_datetime(value: Any) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value
    text = str(value)
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    return datetime.fromisoformat(text)
