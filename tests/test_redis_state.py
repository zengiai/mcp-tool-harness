from __future__ import annotations

import json
import os
import uuid

import pytest

from mcp_tool_harness.ports.runtime import QuotaBucketSpec
from mcp_tool_harness.runtime.idempotency import IdempotencyStatus, InMemoryIdempotencyStore
from mcp_tool_harness.runtime.limiter import MultiDimensionalRateLimiter, RateLimitRule
from mcp_tool_harness.runtime.redis_stores import (
    DEFAULT_REDIS_PREFIX,
    IDEMPOTENCY_LUA,
    QUOTA_LUA,
    InProcessRedis,
    RedisIdempotencyStore,
    RedisRateLimitStore,
)
from mcp_tool_harness.runtime.state_rules import plan_quota_acquire


@pytest.mark.asyncio
async def test_redis_idempotency_fingerprint_conflict_does_not_overwrite(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = {"now": 10.0}
    monkeypatch.setattr("mcp_tool_harness.runtime.idempotency.time.monotonic", lambda: clock["now"])
    client = InProcessRedis()
    redis_store = RedisIdempotencyStore(
        client=client,
        clock=lambda: clock["now"],
        default_ttl=30,
        max_attempts=2,
    )
    memory = InMemoryIdempotencyStore(default_ttl=30, max_attempts=2)

    first = await redis_store.start("order-1", fingerprint="fp-a", metadata={"request_id": "r1"})
    memory_first = await memory.start("order-1", fingerprint="fp-a", metadata={"request_id": "r1"})
    assert first.accepted is True
    assert first.reason == memory_first.reason == "accepted"
    assert first.record is not None and first.record.attempt_count == 1
    await redis_store.complete("order-1", {"reserved": True})
    await memory.complete("order-1", {"reserved": True})

    conflict = await redis_store.start("order-1", fingerprint="fp-b")
    memory_conflict = await memory.start("order-1", fingerprint="fp-b")
    assert conflict.accepted is False
    assert conflict.reason == memory_conflict.reason == "fingerprint_mismatch"
    assert conflict.record is not None
    assert conflict.record.fingerprint == "fp-a"
    assert conflict.record.result == {"reserved": True}
    stored = await redis_store.get("order-1")
    assert stored is not None
    assert stored.status is IdempotencyStatus.COMPLETED
    assert stored.fingerprint == "fp-a"
    assert stored.result == {"reserved": True}
    assert list(client.values) == [f"{DEFAULT_REDIS_PREFIX}idempotency:order-1"]

    replay = await redis_store.start("order-1", fingerprint="fp-a")
    assert replay.replay is True
    assert replay.reason == "completed_replay"
    assert replay.record is not None and replay.record.result == {"reserved": True}

    await redis_store.start("blank-fp", fingerprint="")
    await redis_store.complete("blank-fp", "kept")
    blank = await redis_store.start("blank-fp", fingerprint="other")
    assert blank.replay is True
    assert blank.reason == "completed_replay"

    await redis_store.start("retry-me", fingerprint="same")
    await redis_store.fail("retry-me", "downstream")
    retried = await redis_store.start("retry-me", fingerprint="same")
    assert retried.accepted is True
    assert retried.record is not None and retried.record.attempt_count == 2
    await redis_store.fail("retry-me", "downstream again")
    exhausted = await redis_store.start("retry-me", fingerprint="same")
    assert exhausted.reason == "failed_retry_exhausted"

    clock["now"] = 40.0
    assert await redis_store.get("order-1") is None
    assert await memory.get("order-1") is None
    with pytest.raises(KeyError, match="does not exist"):
        await redis_store.complete("missing", {"ok": False})


def test_quota_plan_charges_every_bucket_or_none() -> None:
    specs = (
        QuotaBucketSpec("a", "tool:echo", 2, 0.01, "tool", "a"),
        QuotaBucketSpec("b", "tenant:t1", 1, 0.01, "tenant", "b"),
        QuotaBucketSpec("c", "agent:a", 3, 0.01, "agent", "c"),
    )
    states = {
        "a": {"tokens": 2.0, "updated_at": 1000.0},
        "b": {"tokens": 0.0, "updated_at": 1000.0},
        "c": {"tokens": 3.0, "updated_at": 1000.0},
    }

    denied = plan_quota_acquire(specs, states, 1, 1000.0)

    assert denied["allowed"] is False
    assert denied["writes"] == {}
    assert [item["allowed"] for item in denied["buckets"]] == [True, False, True]
    assert denied["buckets"][0]["remaining"] == 1
    assert denied["buckets"][1]["remaining"] == 0


@pytest.mark.asyncio
async def test_redis_rate_limit_store_is_all_or_nothing() -> None:
    client = InProcessRedis()
    clock = {"now": 1_000.0}
    store = RedisRateLimitStore(client=client, clock=lambda: clock["now"])
    limiter = MultiDimensionalRateLimiter(
        rules=(
            RateLimitRule(dimension="tool", capacity=1, refill_rate=0.01, rule_id="tool-rule"),
            RateLimitRule(dimension="tenant", capacity=5, refill_rate=0.01, rule_id="tenant-rule"),
        ),
        quota_store=store,
    )

    first = await limiter.acquire(tool_name="echo", tenant_id="t1")
    assert first.allowed is True
    assert len(first.decisions) == 2

    second = await limiter.acquire(tool_name="echo", tenant_id="t1")
    assert second.allowed is False
    assert second.rejected_decision is not None
    assert second.rejected_decision.dimension == "tool"

    tenant_key = f"{DEFAULT_REDIS_PREFIX}quota:tenant-rule:tenant:5:0.01:tenant:t1"
    tool_key = f"{DEFAULT_REDIS_PREFIX}quota:tool-rule:tool:1:0.01:tool:echo"
    assert json.loads(client.values[tenant_key])["tokens"] == 4
    assert json.loads(client.values[tool_key])["tokens"] == 0
    assert all(key.startswith(f"{DEFAULT_REDIS_PREFIX}quota:") for key in client.values)


def test_redis_lua_encodes_fingerprint_and_all_or_nothing_rules() -> None:
    assert "mcp_tool_harness_idempotency_v1" in IDEMPOTENCY_LUA
    start_section = IDEMPOTENCY_LUA.split("if existing ~= nil then", 1)[1]
    assert start_section.index("fingerprint_mismatch") < start_section.index('redis.call("SET"')
    assert "mcp_tool_harness_quota_v1" in QUOTA_LUA
    assert QUOTA_LUA.index("if not rejected") < QUOTA_LUA.index('redis.call("SET"')


def test_redis_url_without_package_does_not_open_a_socket(monkeypatch: pytest.MonkeyPatch) -> None:
    real_import = __import__

    def guarded(name, globals=None, locals=None, fromlist=(), level=0):  # type: ignore[no-untyped-def]
        if name == "redis" or name.startswith("redis."):
            raise ModuleNotFoundError(name)
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr("builtins.__import__", guarded)
    with pytest.raises(RuntimeError, match="optional 'redis' package"):
        RedisIdempotencyStore(url="redis://127.0.0.1:6399/0")
    with pytest.raises(RuntimeError, match="optional 'redis' package"):
        RedisRateLimitStore(url="redis://user:secret@127.0.0.1:6399/0")


@pytest.mark.skipif(
    not os.environ.get("MCP_TOOL_HARNESS_REDIS_URL"),
    reason="MCP_TOOL_HARNESS_REDIS_URL is not set",
)
@pytest.mark.asyncio
async def test_real_redis_fingerprint_and_quota() -> None:
    url = os.environ["MCP_TOOL_HARNESS_REDIS_URL"]
    prefix = f"{DEFAULT_REDIS_PREFIX}test:{uuid.uuid4().hex}:"
    idempotency = RedisIdempotencyStore(url=url, prefix=prefix, default_ttl=30)
    quota = RedisRateLimitStore(url=url, prefix=prefix)
    try:
        accepted = await idempotency.start("order-1", fingerprint="fp-a")
        assert accepted.accepted is True
        await idempotency.complete("order-1", {"ok": True})
        conflict = await idempotency.start("order-1", fingerprint="fp-b")
        assert conflict.reason == "fingerprint_mismatch"
        assert conflict.record is not None and conflict.record.result == {"ok": True}

        specs = (
            QuotaBucketSpec("tool-bucket", "tool:echo", 1, 0.01, "tool", "tool-rule"),
            QuotaBucketSpec("tenant-bucket", "tenant:t1", 5, 0.01, "tenant", "tenant-rule"),
        )
        first = await quota.try_acquire_all(specs, 1)
        second = await quota.try_acquire_all(specs, 1)
        assert first.allowed is True
        assert second.allowed is False
        tenant = next(item for item in second.decisions if item.dimension == "tenant")
        assert tenant.allowed is True
        assert tenant.remaining == 4
    finally:
        await idempotency.aclose()
        await quota.aclose()
