from __future__ import annotations

from pathlib import Path

import pytest

from mcp_tool_harness.core.models import (
    ApprovalStatus,
    ApprovalTask,
    PolicyDecision,
    ToolCallContext,
    ToolPolicy,
    ToolServer,
    ToolSpec,
)
from mcp_tool_harness.core.registry import Registry, ToolRegistrationConflict
from mcp_tool_harness.storage.sqlite_store import (
    SqliteApprovalRepository,
    SqliteGovernanceStore,
    SqlitePolicyRepository,
    SqliteToolRepository,
    SqliteToolServerRepository,
)


def _context(principal: str = "agent-a") -> ToolCallContext:
    return ToolCallContext(
        request_id="req-1",
        principal=principal,
        tool_name="coupon.reserve",
        server_id="trade",
        tenant_id="tenant-a",
    )


@pytest.mark.asyncio
async def test_sqlite_repositories_round_trip_list_and_delete(tmp_path: Path) -> None:
    store = SqliteGovernanceStore(tmp_path / "governance.sqlite")
    servers = SqliteToolServerRepository(store)
    tools = SqliteToolRepository(store)
    policies = SqlitePolicyRepository(store)
    approvals = SqliteApprovalRepository(store)

    server = ToolServer(server_id="trade", endpoint="https://trade.example/mcp", name="trade")
    saved_server = await servers.save(server)
    assert saved_server.to_dict() == server.to_dict()
    assert (await servers.get("trade")).to_dict() == server.to_dict()
    saved_server.metadata["mutated"] = True
    assert "mutated" not in (await servers.get("trade")).metadata

    tool = ToolSpec(
        server_id="trade",
        name="coupon.reserve",
        description="Reserve coupon",
        input_schema={"type": "object", "properties": {"order_id": {"type": "string"}}},
        metadata={"owner": "trade"},
    )
    saved_tool = await tools.save(tool)
    assert saved_tool.to_dict() == tool.to_dict()
    assert (await tools.get(tool.tool_id)).schema_hash == tool.schema_hash
    assert (await tools.get_by_identity("trade", "coupon.reserve")).tool_id == tool.tool_id

    other = ToolSpec(server_id="pay", name="payment.refund", description="Refund")
    disabled = ToolSpec(
        server_id="trade",
        name="coupon.hold",
        description="Hold coupon",
        enabled=False,
    )
    await tools.save(other)
    await tools.save(disabled)
    listed = await tools.list_tools(server_id="trade", enabled=True)
    assert [item.tool_id for item in listed] == [tool.tool_id]

    global_policy = ToolPolicy(tool_name="*", risk_level="l0")
    trade_policy = ToolPolicy(
        server_id="trade",
        tool_name="coupon.reserve",
        allowed_agents=frozenset({"coupon-agent"}),
        rate_limits=({"dimension": "tenant_tool", "capacity": 10, "refill_rate": 1},),
    )
    other_policy = ToolPolicy(server_id="pay", tool_name="payment.refund", enabled=False)
    await policies.save(global_policy)
    await policies.save(trade_policy)
    await policies.save(other_policy)
    assert (await policies.get(trade_policy.policy_id)).to_dict() == trade_policy.to_dict()
    visible = await policies.list_policies(server_id="trade", tool_name="coupon.reserve", enabled=True)
    assert {item.policy_id for item in visible} == {global_policy.policy_id, trade_policy.policy_id}

    first = ApprovalTask(context=_context(), reason="first", requested_by="agent-a")
    second = ApprovalTask(context=_context("agent-b"), reason="second", requested_by="agent-b")
    third = ApprovalTask(
        context=_context(),
        reason="third",
        requested_by="agent-a",
        status=ApprovalStatus.APPROVED,
    )
    await approvals.save(first)
    await approvals.save(second)
    saved_third = await approvals.save(third)
    assert saved_third.to_dict() == third.to_dict()
    assert [item.approval_id for item in await approvals.list_tasks(limit=2)] == [
        second.approval_id,
        third.approval_id,
    ]
    assert [item.approval_id for item in await approvals.list_tasks(status=ApprovalStatus.APPROVED)] == [
        third.approval_id,
    ]
    assert [item.approval_id for item in await approvals.list_tasks(requested_by="agent-a")] == [
        first.approval_id,
        third.approval_id,
    ]
    with pytest.raises(ValueError, match="limit must be positive"):
        await approvals.list_tasks(limit=0)

    assert await tools.delete(tool.tool_id) is True
    assert await tools.get(tool.tool_id) is None
    assert await tools.get_by_identity("trade", "coupon.reserve") is None
    assert await tools.delete(tool.tool_id) is False
    assert await servers.delete("trade") is True
    assert await servers.list_servers() == []
    assert await policies.delete(other_policy.policy_id) is True
    assert await policies.get(other_policy.policy_id) is None

    store.close()
    reopened = SqliteToolRepository(tmp_path / "governance.sqlite")
    assert (await reopened.get(other.tool_id)).name == "payment.refund"


@pytest.mark.asyncio
async def test_sqlite_identity_index_does_not_enforce_registry_conflicts(tmp_path: Path) -> None:
    store = SqliteGovernanceStore(tmp_path / "identity.sqlite")
    tools = SqliteToolRepository(store)
    first = ToolSpec(
        server_id="trade",
        name="coupon.reserve",
        description="Reserve coupon",
        tool_id="tool-a",
        input_schema={"type": "object"},
    )
    second = ToolSpec(
        server_id="trade",
        name="coupon.reserve",
        description="Reserve coupon differently",
        tool_id="tool-b",
        input_schema={"type": "object", "properties": {"order_id": {"type": "string"}}},
    )

    await tools.save(first)
    await tools.save(second)

    assert (await tools.get("tool-a")).schema_hash == first.schema_hash
    assert (await tools.get("tool-b")).schema_hash == second.schema_hash
    assert (await tools.get_by_identity("trade", "coupon.reserve")).tool_id == "tool-b"


@pytest.mark.asyncio
async def test_registry_still_rejects_sqlite_schema_hash_conflict(tmp_path: Path) -> None:
    store = SqliteGovernanceStore(tmp_path / "registry.sqlite")
    registry = Registry(
        tool_repository=SqliteToolRepository(store),
        server_repository=SqliteToolServerRepository(store),
        policy_repository=SqlitePolicyRepository(store),
        cache_ttl_seconds=0,
    )
    original = ToolSpec(
        server_id="trade",
        name="coupon.reserve",
        description="Reserve coupon",
        input_schema={"type": "object"},
    )
    await registry.register_tool(original)
    conflict = ToolSpec(
        server_id="trade",
        name="coupon.reserve",
        description="Reserve coupon",
        input_schema={"type": "object", "properties": {"order_id": {"type": "string"}}},
    )

    with pytest.raises(ToolRegistrationConflict, match="schema_hash"):
        await registry.register_tool(conflict)

    stored = await registry.get_tool_by_identity("trade", "coupon.reserve")
    assert stored.schema_hash == original.schema_hash
    assert stored.tool_id == original.tool_id
    same_schema = await registry.register_tool(
        ToolSpec(
            server_id="trade",
            name="coupon.reserve",
            description="Reserve coupon",
            input_schema={"type": "object"},
        )
    )
    assert same_schema.tool_id == original.tool_id
