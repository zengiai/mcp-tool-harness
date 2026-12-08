"""Adapt the zero-config server gateway onto ``core.gateway.ToolGateway``.

The public SDK contract stays on ``InvocationResponse`` and the existing
exceptions. This module only assembles ``ToolCallContext``, translates
``ToolResult`` status, and injects the in-process limiter, circuit breaker,
approval policy, and idempotency cache.
"""

from __future__ import annotations

import asyncio
import inspect
import threading
import uuid
from typing import Any, Callable, Mapping

from mcp_tool_harness.core.audit import create_default_audit_logger
from mcp_tool_harness.core.gateway import ToolGateway as CoreToolGateway
from mcp_tool_harness.core.models import PolicyDecision, ToolCallContext, ToolCallStatus, ToolResult, ToolSpec
from mcp_tool_harness.core.registry import Registry
from mcp_tool_harness.core.registry import ToolNotFoundError as RegistryToolNotFoundError
from mcp_tool_harness.mcp import InMemoryTransport
from mcp_tool_harness.observability.metrics import create_default_metrics_recorder
from mcp_tool_harness.runtime.circuit_breaker import CircuitBreakerOpenError
from mcp_tool_harness.runtime.idempotency import IdempotencyDecision, IdempotencyRecord, IdempotencyStatus
from mcp_tool_harness.server.api import (
    ApprovalRequiredError,
    CircuitOpenError,
    IdempotencyConflictError,
    InvocationResponse,
    PermissionDeniedError,
    RateLimitExceededError,
    ToolExecutionError,
    ToolHarnessError,
    ToolInputValidationError,
    ToolNotFoundError,
    ToolTimeoutError,
    _fingerprint,
    _limit_key,
    _principal_key,
)
from mcp_tool_harness.server.approval import ALLOW, DENY, REQUIRES_APPROVAL
from mcp_tool_harness.storage.repositories import (
    InMemoryPolicyRepository,
    InMemoryToolRepository,
    InMemoryToolServerRepository,
)

LOCAL_SERVER_ID = "local"
# core.ToolGateway 要求整数超时。零配置未设置超时时不能退回它的 3000 毫秒默认值。
UNLIMITED_TIMEOUT_MS = 86_400_000 * 365
_TIMEOUT_CODES = frozenset({"TOOL_TIMEOUT", "TimeoutError", "ToolTimeoutError"})
_CONFLICT_CODES = frozenset({"IDEMPOTENCY_CONFLICT", "IDEMPOTENCY_IN_PROGRESS"})


class _ThreadingAsyncLock:
    """Async context manager over a thread lock.

    Synchronous ``ToolGateway.invoke`` calls ``asyncio.run`` for every call, so
    an ``asyncio.Lock`` acquired on the first loop cannot be reused on the next.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()

    async def __aenter__(self) -> "_ThreadingAsyncLock":
        self._lock.acquire()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        del exc_type, exc, traceback
        self._lock.release()


class _Allowance:
    def __init__(self, allowed: bool) -> None:
        self.allowed = allowed


def build_tool_call_context(
    *,
    tool_name: str,
    arguments: Mapping[str, Any] | None,
    principal: str | Mapping[str, Any] | None,
    idempotency_key: str | None,
    request_id: str | None,
) -> ToolCallContext:
    """Copy one SDK invocation into the core gateway context."""

    principal_text = _principal_key(principal)
    if not principal_text.strip():
        principal_text = "anonymous"
    context_request_id = request_id if isinstance(request_id, str) and request_id.strip() else f"request_{uuid.uuid4().hex}"
    return ToolCallContext(
        request_id=context_request_id,
        principal=principal_text,
        tool_name=tool_name,
        arguments=dict(arguments or {}),
        server_id=LOCAL_SERVER_ID,
        idempotency_key=idempotency_key,
        metadata={
            "raw_principal": principal,
            "caller_request_id": request_id,
            "agent_id": principal_text,
        },
    )


def translate_tool_result(
    result: ToolResult,
    *,
    tool_name: str,
    request_id: str | None,
    approval_ids: dict[str, str | None] | None = None,
) -> InvocationResponse:
    """Map a core ``ToolResult`` back to the server SDK contract."""

    code = result.error_code or ""
    message = result.error_message or ""
    status = result.status

    if result.success and status is ToolCallStatus.SUCCEEDED:
        return _success_response(result, tool_name=tool_name, request_id=request_id)
    if status is ToolCallStatus.RATE_LIMITED or code == "RATE_LIMITED":
        raise RateLimitExceededError(message or "tool invocation rate limited")
    if code in _CONFLICT_CODES:
        if code == "IDEMPOTENCY_CONFLICT":
            raise IdempotencyConflictError("idempotency key reused with different request data")
        raise IdempotencyConflictError(message or "idempotency key is already in progress")
    if status is ToolCallStatus.CIRCUIT_OPEN or code == "CIRCUIT_OPEN":
        raise CircuitOpenError(message or f"circuit is open for tool '{tool_name}'")
    if code in _TIMEOUT_CODES:
        raise ToolTimeoutError(message or f"tool '{tool_name}' timed out")
    if code == "ToolInputValidationError":
        raise ToolInputValidationError(message or "tool input validation failed")
    if status is ToolCallStatus.PENDING_APPROVAL or code in {"APPROVAL_PENDING", "ApprovalRequiredError"}:
        approval_id = None
        if approval_ids is not None:
            approval_id = approval_ids.pop(result.request_id, None)
        if approval_id is None:
            approval_id = result.metadata.get("approval_id")
        raise ApprovalRequiredError(message or "approval required", approval_id=approval_id)
    if status is ToolCallStatus.DENIED or code in {"PERMISSION_DENIED", "APPROVAL_REJECTED"}:
        raise PermissionDeniedError(message or "permission denied")
    if code == "ToolNotFoundError":
        raise ToolNotFoundError(message or f"tool '{tool_name}' is not registered")
    raise ToolExecutionError(message or f"tool '{tool_name}' failed")


def translate_lookup_error(exc: BaseException, *, tool_name: str) -> ToolHarnessError:
    """Translate registry lookup failures that core gateway does not catch."""

    if isinstance(exc, ToolHarnessError):
        return exc
    if exc.__class__.__name__ == "ToolNotFoundError" or isinstance(exc, RegistryToolNotFoundError):
        return ToolNotFoundError(f"tool '{tool_name}' is not registered")
    return ToolExecutionError(f"tool '{tool_name}' failed: {exc}")


def attach_zero_config_core(gateway: Any) -> None:
    """Create the core gateway and ports used by one zero-config server gateway."""

    tool_repository = InMemoryToolRepository()
    server_repository = InMemoryToolServerRepository()
    policy_repository = InMemoryPolicyRepository()
    for repository in (tool_repository, server_repository, policy_repository):
        _use_threading_lock(repository)
    registry = Registry(
        tool_repository=tool_repository,
        server_repository=server_repository,
        policy_repository=policy_repository,
    )
    transport = InMemoryTransport()
    handlers: dict[str, Callable[..., Any]] = {}
    idempotency = ZeroConfigIdempotencyPort(gateway._idempotency_cache)
    approval = ZeroConfigApprovalCenter()
    audit = create_default_audit_logger()
    metrics = create_default_metrics_recorder()
    _use_threading_lock(audit.sink)
    _use_threading_lock(metrics)
    core = CoreToolGateway(
        registry=registry,
        security=ZeroConfigSecurity(gateway),
        mcp_client=LocalToolClient(gateway, transport, handlers),
        limiter=ZeroConfigRateLimiter(gateway),
        circuit_breaker=ServerCircuitPort(gateway),
        idempotency_store=idempotency,
        approval_center=approval,
        audit=audit,
        metrics=metrics,
        default_timeout_ms=gateway.default_timeout_ms or UNLIMITED_TIMEOUT_MS,
    )
    gateway._core_registry = registry
    gateway._local_transport = transport
    gateway._local_handlers = handlers
    gateway._idempotency_port = idempotency
    gateway._approval_center = approval
    gateway._core = core


def publish_local_tool(gateway: Any, registered: Any, *, replace: bool) -> None:
    """Register one server tool into the core registry and in-memory transport."""

    metadata = registered.metadata
    gateway._local_handlers[metadata.name] = registered.handler
    gateway._local_transport.add_tool(
        metadata.name,
        _expose_handler(registered.handler),
        description=metadata.description,
        input_schema=dict(metadata.input_schema or {}),
    )
    try:
        _run_blocking(_register_spec(gateway, registered, replace=replace))
    except Exception:
        gateway._local_handlers.pop(metadata.name, None)
        gateway._local_transport._tools.pop(metadata.name, None)
        raise


async def invoke_through_core(
    gateway: Any,
    tool_name: str,
    arguments: Mapping[str, Any] | None,
    *,
    principal: str | Mapping[str, Any] | None,
    idempotency_key: str | None,
    request_id: str | None,
) -> InvocationResponse:
    """Run one zero-config invocation through the shared core gateway."""

    args = dict(arguments or {})
    try:
        context = build_tool_call_context(
            tool_name=tool_name,
            arguments=args,
            principal=principal,
            idempotency_key=idempotency_key,
            request_id=request_id,
        )
    except ValueError as exc:
        raise ToolNotFoundError(f"tool '{tool_name}' is not registered") from exc
    if idempotency_key is not None:
        gateway._idempotency_port.remember(idempotency_key, _fingerprint(tool_name, args, principal))
    try:
        result = await gateway._core.invoke(tool_name, args, context)
    except ToolHarnessError:
        raise
    except Exception as exc:
        raise translate_lookup_error(exc, tool_name=tool_name) from exc
    return translate_tool_result(
        result,
        tool_name=tool_name,
        request_id=request_id,
        approval_ids=gateway._approval_center.approval_ids,
    )


class ZeroConfigSecurity:
    """Adapt ``ApprovalPolicy`` to the core gateway security port."""

    def __init__(self, gateway: Any) -> None:
        self._gateway = gateway

    def check_permission(
        self,
        context: ToolCallContext,
        tool: Any,
        args: Mapping[str, Any],
    ) -> PolicyDecision:
        name = str(getattr(tool, "name", None) or context.tool_name)
        decision = self._gateway.approval_policy.evaluate(
            tool_name=name,
            principal=context.metadata.get("raw_principal", context.principal),
            arguments=args,
        )
        if decision.status == ALLOW:
            return PolicyDecision.allow(decision.reason or "allowed")
        if decision.status == DENY:
            denied = PolicyDecision.deny(decision.reason or "permission denied")
            denied.metadata["reason_code"] = "PERMISSION_DENIED"
            return denied
        if decision.status == REQUIRES_APPROVAL:
            required = PolicyDecision.require_approval(decision.reason or "approval required")
            if decision.approval_id is not None:
                required.metadata["approval_id"] = decision.approval_id
            required.metadata["reason_code"] = "APPROVAL_REQUIRED"
            return required
        return PolicyDecision.deny(f"unknown approval decision '{decision.status}'")

    def resolve_timeout_ms(self, context: ToolCallContext, tool: Any) -> int:
        del context
        name = str(getattr(tool, "name", "") or "")
        timeout = _configured_timeout_ms(self._gateway, name)
        if timeout is None:
            return UNLIMITED_TIMEOUT_MS
        return int(timeout)


class ZeroConfigApprovalCenter:
    """Turn an approval requirement into the server 202 signal."""

    def __init__(self) -> None:
        self.approval_ids: dict[str, str | None] = {}

    def request_approval(self, context: ToolCallContext, tool: Any, args: Mapping[str, Any], decision: Any) -> bool:
        del tool, args
        reason = "approval required"
        approval_id = None
        if decision is not None:
            reason = getattr(decision, "reason", None) or reason
            metadata = getattr(decision, "metadata", None) or {}
            approval_id = metadata.get("approval_id")
        self.approval_ids[context.request_id] = approval_id
        raise ApprovalRequiredError(str(reason), approval_id=approval_id)


class ZeroConfigRateLimiter:
    """Keep the fixed-window limiter instead of the enterprise token bucket."""

    def __init__(self, gateway: Any) -> None:
        self._gateway = gateway

    def acquire(self, context: ToolCallContext, tool: Any, args: Mapping[str, Any]) -> _Allowance:
        del args
        name = str(getattr(tool, "name", None) or context.tool_name)
        limit = _configured_rate_limit(self._gateway, name)
        if limit is None:
            return _Allowance(True)
        principal = context.metadata.get("raw_principal", context.principal)
        try:
            self._gateway.rate_limiter.check(_limit_key(name, principal), int(limit))
        except RateLimitExceededError:
            return _Allowance(False)
        return _Allowance(True)


class ServerCircuitPort:
    """Wrap ``server.api.CircuitBreaker`` with the core ``call(tool, func)`` shape."""

    def __init__(self, gateway: Any) -> None:
        self._gateway = gateway

    async def call(self, tool_name: str, func: Callable[[], Any]) -> Any:
        breaker = self._gateway.circuit_breaker
        try:
            await _maybe_await(breaker.before_call(tool_name))
        except CircuitOpenError as exc:
            raise CircuitBreakerOpenError(str(exc)) from exc
        try:
            result = await _maybe_await(func())
        except asyncio.CancelledError:
            await _maybe_await(breaker.record_failure(tool_name))
            raise
        except Exception:
            await _maybe_await(breaker.record_failure(tool_name))
            raise
        await _maybe_await(breaker.record_success(tool_name))
        return result


class ZeroConfigIdempotencyPort:
    """Preserve explicit idempotency keys and ignore core auto keys."""

    def __init__(self, cache: dict[str, tuple[str, InvocationResponse]]) -> None:
        self._cache = cache
        self._results: dict[str, ToolResult] = {}
        self._in_progress: dict[str, str] = {}
        self._seen: dict[str, str] = {}
        self._lock = threading.Lock()

    def remember(self, key: str, fingerprint: str) -> None:
        with self._lock:
            self._seen[key] = fingerprint

    async def start(
        self,
        key: str,
        *,
        fingerprint: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        ttl: float | None = None,
    ) -> IdempotencyDecision:
        del ttl
        if (metadata or {}).get("auto_key"):
            return IdempotencyDecision(True, False, False, None, "auto_bypass")
        with self._lock:
            server_fp = self._seen.get(key, fingerprint)
            cached = self._cache.get(key)
            if cached is not None:
                cached_fp, cached_response = cached
                stored = self._result_for_replay(key, cached_response)
                record = _idempotency_record(key, IdempotencyStatus.COMPLETED, cached_fp, stored)
                if server_fp != cached_fp:
                    return IdempotencyDecision(False, False, False, record, "fingerprint_mismatch")
                return IdempotencyDecision(False, True, False, record, "completed_replay")
            active = self._in_progress.get(key)
            if active is not None:
                record = _idempotency_record(key, IdempotencyStatus.IN_PROGRESS, active, None)
                if server_fp != active:
                    return IdempotencyDecision(False, False, False, record, "fingerprint_mismatch")
                return IdempotencyDecision(False, False, True, record, "already_in_progress")
            self._in_progress[key] = server_fp or ""
            record = _idempotency_record(key, IdempotencyStatus.IN_PROGRESS, server_fp, None)
            return IdempotencyDecision(True, False, False, record, "accepted")

    async def complete(self, key: str, result: Any = None) -> None:
        with self._lock:
            fingerprint = self._in_progress.pop(key, None)
            if fingerprint is None or not isinstance(result, ToolResult):
                return
            caller_request_id = result.metadata.get("caller_request_id")
            if not isinstance(caller_request_id, str):
                caller_request_id = None
            self._cache[key] = (
                fingerprint,
                InvocationResponse(
                    status="success",
                    tool_name=str(result.metadata.get("tool_name") or ""),
                    result=result.output,
                    request_id=caller_request_id,
                ),
            )
            self._results[key] = result

    async def fail(self, key: str, error: BaseException | str) -> None:
        del error
        with self._lock:
            self._in_progress.pop(key, None)

    def _result_for_replay(self, key: str, cached_response: InvocationResponse) -> ToolResult:
        stored = self._results.get(key)
        if isinstance(stored, ToolResult):
            return stored
        rebuilt = ToolResult.success_result(call_id=key, data=cached_response.result)
        rebuilt.metadata["tool_name"] = cached_response.tool_name
        rebuilt.metadata["caller_request_id"] = cached_response.request_id
        return rebuilt


class LocalToolClient:
    """Execute a registered function as the MCP call behind the core gateway."""

    def __init__(
        self,
        gateway: Any,
        transport: InMemoryTransport,
        handlers: dict[str, Callable[..., Any]],
    ) -> None:
        self._gateway = gateway
        self.transport = transport
        self._handlers = handlers

    async def call_tool(
        self,
        name: str,
        arguments: Mapping[str, Any] | None = None,
        *,
        context: ToolCallContext | None = None,
        tool_spec: Any = None,
    ) -> ToolResult:
        del tool_spec
        args = dict(arguments or {})
        self.transport.requests.append({"method": "tools/call", "params": {"name": name, "arguments": args}})
        handler = self._handlers.get(name)
        if handler is None:
            raise ToolNotFoundError(f"tool '{name}' is not registered")
        try:
            value = await _invoke_handler(self._gateway, name, handler, args)
        except ToolTimeoutError:
            raise
        except Exception as exc:
            raise ToolExecutionError(f"tool '{name}' failed: {exc}") from exc
        result = ToolResult.success_result(
            call_id=context.call_id if context is not None else None,
            trace_id=context.trace_id if context is not None else None,
            data=value,
        )
        result.metadata["tool_name"] = name
        if context is not None:
            result.metadata["caller_request_id"] = context.metadata.get("caller_request_id")
        return result


def _success_response(result: ToolResult, *, tool_name: str, request_id: str | None) -> InvocationResponse:
    visible_request_id = request_id
    if visible_request_id is None and result.metadata.get("cached"):
        stored = result.metadata.get("caller_request_id")
        visible_request_id = stored if isinstance(stored, str) else None
    return InvocationResponse(
        status="success",
        tool_name=tool_name,
        result=result.output,
        cached=bool(result.metadata.get("cached")),
        request_id=visible_request_id,
    )


def _configured_timeout_ms(gateway: Any, name: str) -> int | None:
    timeout = None
    try:
        registered = gateway.registry.get(name)
    except KeyError:
        registered = None
    if registered is not None:
        timeout = registered.metadata.timeout_ms
    if timeout is None:
        timeout = gateway.default_timeout_ms
    return timeout


def _configured_rate_limit(gateway: Any, name: str) -> int | None:
    limit = None
    try:
        registered = gateway.registry.get(name)
    except KeyError:
        registered = None
    if registered is not None:
        limit = registered.metadata.rate_limit_per_minute
    if limit is None:
        limit = gateway.default_rate_limit_per_minute
    return limit


async def _invoke_handler(
    gateway: Any,
    name: str,
    handler: Callable[..., Any],
    args: Mapping[str, Any],
) -> Any:
    if inspect.iscoroutinefunction(handler):
        value = await handler(**dict(args))
    elif _configured_timeout_ms(gateway, name) is not None:
        value = await asyncio.to_thread(handler, **dict(args))
    else:
        value = handler(**dict(args))
    if inspect.isawaitable(value):
        return await value
    return value


async def _register_spec(gateway: Any, registered: Any, *, replace: bool) -> None:
    spec = _tool_spec(registered)
    registry: Registry = gateway._core_registry
    if replace:
        try:
            existing = await registry.get_tool_by_identity(*spec.identity)
        except RegistryToolNotFoundError:
            existing = None
        if existing is not None and existing.schema_hash != spec.schema_hash:
            await registry.unregister_tool(existing.tool_id)
    await registry.register_tool(spec)


def _tool_spec(registered: Any) -> ToolSpec:
    metadata = registered.metadata
    description = metadata.description.strip() or metadata.name
    return ToolSpec(
        name=metadata.name,
        description=description,
        input_schema=dict(metadata.input_schema or {}),
        output_schema=dict(metadata.output_schema or {}),
        server_id=LOCAL_SERVER_ID,
        metadata={
            "timeout_ms": metadata.timeout_ms,
            "rate_limit_per_minute": metadata.rate_limit_per_minute,
            "permissions": list(metadata.permissions),
            "tags": list(metadata.tags),
            "idempotent": metadata.idempotent,
        },
    )


def _expose_handler(handler: Callable[..., Any]) -> Callable[[Mapping[str, Any]], Any]:
    def run(arguments: Mapping[str, Any]) -> Any:
        args = dict(arguments or {})
        if inspect.iscoroutinefunction(handler):
            return _run_blocking(handler(**args))
        return handler(**args)

    return run


def _idempotency_record(
    key: str,
    status: IdempotencyStatus,
    fingerprint: str | None,
    result: ToolResult | None,
) -> IdempotencyRecord:
    return IdempotencyRecord(key=key, status=status, fingerprint=fingerprint, result=result)


async def _maybe_await(value: Any) -> Any:
    if inspect.isawaitable(value):
        return await value
    return value


def _use_threading_lock(obj: Any) -> None:
    obj._lock = _ThreadingAsyncLock()


def _run_blocking(awaitable: Any) -> Any:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(awaitable)

    box: dict[str, Any] = {}

    def _target() -> None:
        try:
            box["value"] = asyncio.run(awaitable)
        except BaseException as exc:  # noqa: BLE001 - propagate after the helper thread joins.
            box["error"] = exc

    thread = threading.Thread(target=_target, name="mcp-tool-harness-registry")
    thread.start()
    thread.join()
    if "error" in box:
        raise box["error"]
    return box.get("value")
