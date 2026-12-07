from __future__ import annotations

import pytest

from mcp_tool_harness.core.models import ToolCallStatus, ToolResult
from mcp_tool_harness.core.registry import ToolNotFoundError as RegistryToolNotFoundError
from mcp_tool_harness.server import (
    ApprovalPolicy,
    ApprovalRequiredError,
    CircuitOpenError,
    IdempotencyConflictError,
    PermissionDeniedError,
    RateLimitExceededError,
    ToolExecutionError,
    ToolGateway,
    ToolInputValidationError,
    ToolNotFoundError,
    ToolTimeoutError,
)
from mcp_tool_harness.server.core_bridge import (
    build_tool_call_context,
    translate_lookup_error,
    translate_tool_result,
)


def test_build_tool_call_context_preserves_raw_principal_and_request_id() -> None:
    context = build_tool_call_context(
        tool_name="math.add",
        arguments={"left": 1},
        principal={"subject": "agent-a"},
        idempotency_key="idem-1",
        request_id="req-1",
    )

    assert context.tool_name == "math.add"
    assert context.principal == "agent-a"
    assert context.server_id == "local"
    assert context.idempotency_key == "idem-1"
    assert context.request_id == "req-1"
    assert context.metadata["raw_principal"] == {"subject": "agent-a"}
    assert context.metadata["caller_request_id"] == "req-1"
    assert dict(context.arguments) == {"left": 1}


def test_build_tool_call_context_generates_request_id_without_changing_caller_value() -> None:
    context = build_tool_call_context(
        tool_name="echo",
        arguments=None,
        principal=None,
        idempotency_key=None,
        request_id=None,
    )

    assert context.principal == "anonymous"
    assert context.request_id.startswith("request_")
    assert context.metadata["caller_request_id"] is None


def test_translate_success_and_cached_replay() -> None:
    success = ToolResult.success_result(call_id="generated", data={"value": 5})
    response = translate_tool_result(success, tool_name="math.add", request_id="req-1")
    assert response.status == "success"
    assert response.result == {"value": 5}
    assert response.cached is False
    assert response.request_id == "req-1"

    replay = ToolResult.success_result(call_id="generated", data={"value": 5})
    replay.metadata["cached"] = True
    replay.metadata["caller_request_id"] = "req-old"
    cached = translate_tool_result(replay, tool_name="math.add", request_id=None)
    assert cached.cached is True
    assert cached.request_id == "req-old"
    assert cached.result == {"value": 5}


@pytest.mark.parametrize(
    ("status", "code", "message", "expected"),
    [
        (ToolCallStatus.RATE_LIMITED, "RATE_LIMITED", "tool invocation rate limited", RateLimitExceededError),
        (ToolCallStatus.DENIED, "PERMISSION_DENIED", "principal is not allowed", PermissionDeniedError),
        (ToolCallStatus.FAILED, "ToolInputValidationError", "missing required arguments: right", ToolInputValidationError),
        (ToolCallStatus.CIRCUIT_OPEN, "CIRCUIT_OPEN", "circuit is open for tool 'unstable'", CircuitOpenError),
        (ToolCallStatus.FAILED, "IDEMPOTENCY_CONFLICT", "idempotency rejected: fingerprint_mismatch", IdempotencyConflictError),
        (ToolCallStatus.FAILED, "TOOL_TIMEOUT", "tool slow timed out after 10ms", ToolTimeoutError),
        (ToolCallStatus.FAILED, "ToolExecutionError", "tool 'unstable' failed: backend unavailable", ToolExecutionError),
        (ToolCallStatus.FAILED, "ToolNotFoundError", "tool 'missing' is not registered", ToolNotFoundError),
    ],
)
def test_translate_tool_result_status(status: ToolCallStatus, code: str, message: str, expected: type[Exception]) -> None:
    result = ToolResult.failed(
        request_id="req-1",
        error_code=code,
        error_message=message,
        status=status,
    )

    with pytest.raises(expected, match=message if code != "IDEMPOTENCY_CONFLICT" else "different request data"):
        translate_tool_result(result, tool_name="tool", request_id="req-1")


def test_translate_approval_required_keeps_approval_id() -> None:
    result = ToolResult.failed(
        request_id="req-approval",
        error_code="ApprovalRequiredError",
        error_message="tool 'payment.refund' requires human approval",
        status=ToolCallStatus.FAILED,
    )

    with pytest.raises(ApprovalRequiredError, match="requires human approval") as exc:
        translate_tool_result(
            result,
            tool_name="payment.refund",
            request_id="req-approval",
            approval_ids={"req-approval": "approval-001"},
        )

    assert exc.value.approval_id == "approval-001"


def test_translate_lookup_error_uses_server_not_found() -> None:
    translated = translate_lookup_error(RegistryToolNotFoundError("missing"), tool_name="missing")

    assert isinstance(translated, ToolNotFoundError)
    assert translated.status_code == 404
    assert "missing" in str(translated)


def test_list_tools_stays_on_server_registry() -> None:
    gateway = ToolGateway(default_rate_limit_per_minute=None)
    gateway.register_tool("echo", lambda text: text)

    listed = gateway.list_tools()

    assert listed[0]["name"] == "echo"
    assert listed[0]["description"] == ""
    assert "echo" in gateway._local_transport._tools


@pytest.mark.asyncio
async def test_register_tool_is_visible_to_core_registry() -> None:
    gateway = ToolGateway(default_rate_limit_per_minute=None)
    gateway.register_tool("math.add", lambda left: {"left": left}, description="Add")

    spec = await gateway._core_registry.get_tool_by_identity("local", "math.add", "1.0.0")

    assert spec.name == "math.add"
    assert spec.description == "Add"
    response = await gateway.ainvoke("math.add", {"left": 2})
    assert response.result == {"left": 2}


@pytest.mark.asyncio
async def test_server_gateway_delegates_to_core_gateway() -> None:
    gateway = ToolGateway(default_rate_limit_per_minute=None)
    gateway.register_tool("echo", lambda text: {"text": text})
    seen: dict[str, object] = {}
    original = gateway._core.invoke

    async def spy(tool_name: str, args: dict[str, object], context: object, **kwargs: object) -> object:
        seen["tool_name"] = tool_name
        seen["context_type"] = type(context).__name__
        return await original(tool_name, args, context, **kwargs)

    gateway._core.invoke = spy

    response = await gateway.ainvoke("echo", {"text": "hi"}, principal="agent-a", request_id="req-9")

    assert seen == {"tool_name": "echo", "context_type": "ToolCallContext"}
    assert response.result == {"text": "hi"}
    assert response.request_id == "req-9"


def test_schema_permission_and_approval_do_not_open_the_circuit() -> None:
    policy = ApprovalPolicy(
        denied_tools=("danger.*",),
        approval_required_tools=("payment.refund",),
        approval_id_factory=lambda: "approval-001",
    )
    gateway = ToolGateway(
        approval_policy=policy,
        default_rate_limit_per_minute=None,
        circuit_failure_threshold=1,
    )
    gateway.register_tool(
        "math.add",
        lambda left: {"left": left},
        input_schema={
            "type": "object",
            "properties": {"left": {"type": "integer"}},
            "required": ["left"],
        },
    )
    gateway.register_tool("danger.delete", lambda: "no")
    gateway.register_tool("payment.refund", lambda order_id: order_id)

    with pytest.raises(ToolInputValidationError):
        gateway.invoke("math.add", {})
    with pytest.raises(PermissionDeniedError):
        gateway.invoke("danger.delete")
    with pytest.raises(ApprovalRequiredError) as exc:
        gateway.invoke("payment.refund", {"order_id": "O-1"})

    assert exc.value.approval_id == "approval-001"
    assert gateway.invoke("math.add", {"left": 2}).result == {"left": 2}
