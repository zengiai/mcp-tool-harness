"""Optional Redis stores for idempotency and multi-dimensional quota.

Importing this module does not import ``redis`` and does not open a socket.
The client is imported only when a store is constructed with a URL and no
injected client. ``InProcessRedis`` runs the same decision functions as the
Lua scripts and is what the default test suite uses.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from mcp_tool_harness.ports.runtime import IdempotencyStore, QuotaBucketSpec, QuotaStore
from mcp_tool_harness.runtime.idempotency import IdempotencyDecision, IdempotencyRecord, IdempotencyStatus
from mcp_tool_harness.runtime.limiter import RateLimitDecision, _summarize_decisions
from mcp_tool_harness.runtime.state_rules import apply_idempotency_command, plan_quota_acquire
from mcp_tool_harness.storage.model_codec import tool_result_from_dict

DEFAULT_REDIS_PREFIX = "mcp_tool_harness:"
_MODEL_MARKER = "__mcp_tool_harness_model__"

# Lua 5.1, as shipped with Redis. Keep this aligned with apply_idempotency_command.
IDEMPOTENCY_LUA = r"""
-- mcp_tool_harness_idempotency_v1
local key = KEYS[1]
local command = cjson.decode(ARGV[1])
local now = tonumber(command["now"])
local op = command["op"]

local function is_blank(value)
  if value == nil or value == cjson.null then
    return true
  end
  if type(value) == "string" and value == "" then
    return true
  end
  return false
end

local function is_expired(record)
  if record == nil then
    return false
  end
  local expires_at = record["expires_at"]
  if expires_at == nil or expires_at == cjson.null then
    return false
  end
  return now >= tonumber(expires_at)
end

local function read_record()
  local raw = redis.call("GET", key)
  if raw == false or raw == nil then
    return nil
  end
  return cjson.decode(raw)
end

local function decision(record, accepted, replay, in_progress, reason, write)
  return cjson.encode({
    kind = "decision",
    write = write,
    delete = false,
    accepted = accepted,
    replay = replay,
    in_progress = in_progress,
    reason = reason,
    record = record
  })
end

local existing = read_record()
local expired = is_expired(existing)
if expired then
  existing = nil
end

if op == "get" then
  if existing == nil then
    if expired then
      redis.call("DEL", key)
    end
    return cjson.encode({kind = "none", write = expired, delete = expired, record = cjson.null})
  end
  return cjson.encode({kind = "record", write = false, delete = false, record = existing})
end

if op == "complete" or op == "fail" then
  if existing == nil then
    if expired then
      redis.call("DEL", key)
    end
    return cjson.encode({kind = "error", error = "missing", write = expired, delete = expired, record = cjson.null})
  end
  existing["updated_at"] = now
  if op == "complete" then
    existing["status"] = "completed"
    existing["result"] = command["result"]
    existing["error"] = cjson.null
  else
    existing["status"] = "failed"
    existing["error"] = command["error"]
  end
  redis.call("SET", key, cjson.encode(existing))
  return cjson.encode({kind = "record", write = true, delete = false, record = existing})
end

if existing ~= nil then
  local existing_fp = existing["fingerprint"]
  local fingerprint = command["fingerprint"]
  if (not is_blank(existing_fp)) and (not is_blank(fingerprint)) and existing_fp ~= fingerprint then
    return decision(existing, false, false, false, "fingerprint_mismatch", false)
  end
  local status = existing["status"]
  if status == "completed" then
    return decision(existing, false, true, false, "completed_replay", false)
  end
  if status == "in_progress" then
    return decision(existing, false, false, true, "already_in_progress", false)
  end
  if status == "failed" and not command["retry_failed"] then
    return decision(existing, false, false, false, "failed_not_retryable", false)
  end
  if status == "failed" and tonumber(existing["attempt_count"]) >= tonumber(command["max_attempts"]) then
    return decision(existing, false, false, false, "failed_retry_exhausted", false)
  end
end

local attempt_count = 1
local created_at = now
if existing ~= nil and existing["status"] == "failed" then
  attempt_count = tonumber(existing["attempt_count"]) + 1
  created_at = tonumber(existing["created_at"])
end

local metadata = command["metadata"]
if metadata == nil or metadata == cjson.null then
  metadata = {}
end
local fingerprint = command["fingerprint"]
if fingerprint == nil then
  fingerprint = cjson.null
end

local record = {
  key = command["key"],
  status = "in_progress",
  fingerprint = fingerprint,
  result = cjson.null,
  error = cjson.null,
  attempt_count = attempt_count,
  metadata = metadata,
  created_at = created_at,
  updated_at = now,
  expires_at = now + tonumber(command["ttl"])
}
redis.call("SET", key, cjson.encode(record))
return decision(record, true, false, false, "accepted", true)
"""

# Lua 5.1. Keep this aligned with plan_quota_acquire: charge every bucket or none.
QUOTA_LUA = r"""
-- mcp_tool_harness_quota_v1
local command = cjson.decode(ARGV[1])
local cost = tonumber(command["cost"])
local now = tonumber(command["now"])
local specs = command["buckets"]
local planned = {}
local rejected = false

for i, spec in ipairs(specs) do
  local raw = redis.call("GET", KEYS[i])
  local tokens
  if raw == false or raw == nil then
    tokens = tonumber(spec["capacity"])
  else
    local state = cjson.decode(raw)
    local elapsed = now - tonumber(state["updated_at"])
    if elapsed < 0 then
      elapsed = 0
    end
    tokens = tonumber(state["tokens"]) + elapsed * tonumber(spec["refill_rate"])
    local capacity = tonumber(spec["capacity"])
    if tokens > capacity then
      tokens = capacity
    end
  end
  local allowed = tokens >= cost
  local remaining = tokens
  local retry_after = 0
  if allowed then
    remaining = tokens - cost
  else
    rejected = true
    retry_after = (cost - tokens) / tonumber(spec["refill_rate"])
  end
  planned[i] = {
    allowed = allowed,
    key = spec["key"],
    remaining = remaining,
    retry_after = retry_after,
    capacity = tonumber(spec["capacity"]),
    refill_rate = tonumber(spec["refill_rate"]),
    dimension = spec["dimension"],
    rule_id = spec["rule_id"],
    bucket_id = spec["bucket_id"],
    tokens_after_refill = tokens
  }
end

if not rejected then
  for i, item in ipairs(planned) do
    redis.call("SET", KEYS[i], cjson.encode({
      tokens = item["tokens_after_refill"] - cost,
      updated_at = now
    }))
  end
end

local public_buckets = {}
for i, item in ipairs(planned) do
  public_buckets[i] = {
    allowed = item["allowed"],
    key = item["key"],
    remaining = item["remaining"],
    retry_after = item["retry_after"],
    capacity = item["capacity"],
    refill_rate = item["refill_rate"],
    dimension = item["dimension"],
    rule_id = item["rule_id"]
  }
end

return cjson.encode({allowed = (not rejected), buckets = public_buckets})
"""


class InProcessRedis:
    """Process-local Redis double. It executes the shared decision functions.

    The double never opens a socket. Real Redis runs the Lua scripts above,
    which encode the same fingerprint and all-or-nothing quota rules.
    """

    def __init__(self) -> None:
        self.values: dict[str, str] = {}

    async def eval(self, script: str, keys: Sequence[str], args: Sequence[str]) -> str:
        if "mcp_tool_harness_idempotency_v1" in script:
            return self._idempotency(keys, args)
        if "mcp_tool_harness_quota_v1" in script:
            return self._quota(keys, args)
        raise RuntimeError("InProcessRedis received an unknown script")

    def _idempotency(self, keys: Sequence[str], args: Sequence[str]) -> str:
        key = keys[0]
        command = json.loads(args[0])
        existing = json.loads(self.values[key]) if key in self.values else None
        response = apply_idempotency_command(existing, command)
        if response.get("write"):
            if response.get("delete") or response.get("record") is None:
                self.values.pop(key, None)
            else:
                self.values[key] = _dump(response["record"])
        return _dump({name: value for name, value in response.items() if name not in {"write", "delete"}})

    def _quota(self, keys: Sequence[str], args: Sequence[str]) -> str:
        command = json.loads(args[0])
        specs = tuple(
            QuotaBucketSpec(
                bucket_id=str(item["bucket_id"]),
                key=str(item["key"]),
                capacity=float(item["capacity"]),
                refill_rate=float(item["refill_rate"]),
                dimension=None if item.get("dimension") is None else str(item["dimension"]),
                rule_id=None if item.get("rule_id") is None else str(item["rule_id"]),
            )
            for item in command["buckets"]
        )
        states: dict[str, dict[str, Any]] = {}
        for index, spec in enumerate(specs):
            raw = self.values.get(keys[index])
            if raw is not None:
                states[spec.bucket_id] = json.loads(raw)
        planned = plan_quota_acquire(specs, states, float(command["cost"]), float(command["now"]))
        for index, spec in enumerate(specs):
            write = planned["writes"].get(spec.bucket_id)
            if write is not None:
                self.values[keys[index]] = _dump(write)
        return _dump({"allowed": planned["allowed"], "buckets": planned["buckets"]})


class _AsyncRedisAdapter:
    def __init__(self, client: Any) -> None:
        self._client = client

    async def eval(self, script: str, keys: Sequence[str], args: Sequence[str]) -> str:
        result = await self._client.eval(script, len(keys), *keys, *args)
        if isinstance(result, str):
            return result
        if result is None:
            return "null"
        return str(result)


class RedisIdempotencyStore(IdempotencyStore):
    """Redis idempotency with the same start/complete/fail/get decisions as memory."""

    def __init__(
        self,
        client: Any | None = None,
        *,
        url: str | None = None,
        prefix: str = DEFAULT_REDIS_PREFIX,
        default_ttl: float = 300.0,
        retry_failed: bool = True,
        max_attempts: int = 3,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if default_ttl <= 0:
            raise ValueError("default_ttl must be positive")
        if max_attempts <= 0:
            raise ValueError("max_attempts must be positive")
        self._client = client if client is not None else _connect_redis(url)
        self.prefix = prefix
        self.default_ttl = default_ttl
        self.retry_failed = retry_failed
        self.max_attempts = max_attempts
        self._clock = clock or time.time

    async def start(
        self,
        key: str,
        *,
        ttl: float | None = None,
        fingerprint: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> IdempotencyDecision:
        ttl = self.default_ttl if ttl is None else ttl
        if ttl <= 0:
            raise ValueError("ttl must be positive")
        response = await self._command(
            key,
            {
                "op": "start",
                "now": float(self._clock()),
                "ttl": float(ttl),
                "fingerprint": fingerprint,
                "metadata": dict(metadata or {}),
                "key": key,
                "retry_failed": self.retry_failed,
                "max_attempts": self.max_attempts,
            },
        )
        return _decision_from_response(response)

    async def complete(self, key: str, result: Any = None) -> IdempotencyRecord:
        response = await self._command(
            key,
            {
                "op": "complete",
                "now": float(self._clock()),
                "key": key,
                "result": encode_result(result),
            },
        )
        return _require_record(key, response)

    async def fail(self, key: str, error: BaseException | str) -> IdempotencyRecord:
        response = await self._command(
            key,
            {
                "op": "fail",
                "now": float(self._clock()),
                "key": key,
                "error": str(error),
            },
        )
        return _require_record(key, response)

    async def get(self, key: str) -> IdempotencyRecord | None:
        response = await self._command(key, {"op": "get", "now": float(self._clock()), "key": key})
        if response.get("kind") == "none" or response.get("record") is None:
            return None
        return _record_from_payload(response["record"])

    async def _command(self, key: str, command: Mapping[str, Any]) -> dict[str, Any]:
        raw = await _eval(self._client, IDEMPOTENCY_LUA, [self._storage_key(key)], [_dump(dict(command))])
        payload = json.loads(raw)
        if not isinstance(payload, dict):
            raise RuntimeError("idempotency script returned a non-object response")
        return payload

    def _storage_key(self, key: str) -> str:
        return f"{self.prefix}idempotency:{key}"

    async def aclose(self) -> None:
        await _aclose_client(self._client)


class RedisRateLimitStore(QuotaStore):
    """One Lua (or the shared pure function) charges every bucket or none."""

    def __init__(
        self,
        client: Any | None = None,
        *,
        url: str | None = None,
        prefix: str = DEFAULT_REDIS_PREFIX,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._client = client if client is not None else _connect_redis(url)
        self.prefix = prefix
        self._clock = clock or time.time

    async def try_acquire_all(
        self,
        buckets: Sequence[QuotaBucketSpec],
        cost: float,
    ) -> RateLimitDecision:
        if cost <= 0:
            raise ValueError("cost must be positive")
        ordered = tuple(sorted(buckets, key=lambda item: item.bucket_id))
        if not ordered:
            return RateLimitDecision(
                allowed=True,
                key="",
                remaining=float("inf"),
                retry_after=0.0,
                capacity=float("inf"),
                refill_rate=float("inf"),
            )
        command = {
            "cost": float(cost),
            "now": float(self._clock()),
            "buckets": [
                {
                    "bucket_id": item.bucket_id,
                    "key": item.key,
                    "capacity": float(item.capacity),
                    "refill_rate": float(item.refill_rate),
                    "dimension": item.dimension,
                    "rule_id": item.rule_id,
                }
                for item in ordered
            ],
        }
        raw = await _eval(
            self._client,
            QUOTA_LUA,
            [self._storage_key(item.bucket_id) for item in ordered],
            [_dump(command)],
        )
        payload = json.loads(raw)
        return _decision_from_quota(payload)

    def _storage_key(self, bucket_id: str) -> str:
        return f"{self.prefix}quota:{bucket_id}"

    async def aclose(self) -> None:
        await _aclose_client(self._client)


def encode_result(value: Any) -> Any:
    from mcp_tool_harness.core.models import ToolResult

    if isinstance(value, ToolResult):
        return {_MODEL_MARKER: "ToolResult", "payload": value.to_dict()}
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, Mapping):
        return {str(key): encode_result(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [encode_result(item) for item in value]
    raise TypeError(
        f"idempotency result of type {type(value).__name__} is not JSON serializable"
    )


def decode_result(value: Any) -> Any:
    if isinstance(value, dict) and value.get(_MODEL_MARKER) == "ToolResult":
        return tool_result_from_dict(value["payload"])
    if isinstance(value, dict) and _MODEL_MARKER not in value:
        return {str(key): decode_result(item) for key, item in value.items()}
    if isinstance(value, list):
        return [decode_result(item) for item in value]
    return value


def _connect_redis(url: str | None) -> _AsyncRedisAdapter:
    if not url:
        raise ValueError("Redis store requires a client or url")
    try:
        from redis.asyncio import Redis
    except ImportError as exc:
        raise RuntimeError(
            "Redis store requires the optional 'redis' package. Install it with `pip install redis`."
        ) from exc
    return _AsyncRedisAdapter(Redis.from_url(url, decode_responses=True))


async def _aclose_client(client: Any) -> None:
    inner = getattr(client, "_client", client)
    closer = getattr(inner, "aclose", None) or getattr(inner, "close", None)
    if closer is None:
        return
    result = closer()
    if hasattr(result, "__await__"):
        await result


async def _eval(client: Any, script: str, keys: Sequence[str], args: Sequence[str]) -> str:
    evaluator = getattr(client, "eval", None)
    if evaluator is None:
        raise RuntimeError("Redis client must expose eval(script, keys, args)")
    result = evaluator(script, keys, args)
    if hasattr(result, "__await__"):
        result = await result
    if isinstance(result, str):
        return result
    if result is None:
        return "null"
    return str(result)


def _decision_from_response(response: Mapping[str, Any]) -> IdempotencyDecision:
    if response.get("kind") == "error":
        raise KeyError("Idempotency key does not exist")
    record_payload = response.get("record")
    record = None if record_payload is None else _record_from_payload(record_payload)
    return IdempotencyDecision(
        accepted=bool(response.get("accepted")),
        replay=bool(response.get("replay")),
        in_progress=bool(response.get("in_progress")),
        record=record,
        reason=str(response.get("reason") or ""),
    )


def _require_record(key: str, response: Mapping[str, Any]) -> IdempotencyRecord:
    if response.get("kind") == "error" or response.get("record") is None:
        raise KeyError(f"Idempotency key '{key}' does not exist")
    return _record_from_payload(response["record"])


def _record_from_payload(payload: Mapping[str, Any]) -> IdempotencyRecord:
    return IdempotencyRecord(
        key=str(payload["key"]),
        status=IdempotencyStatus(str(payload["status"])),
        fingerprint=None if payload.get("fingerprint") is None else str(payload.get("fingerprint")),
        result=decode_result(payload.get("result")),
        error=None if payload.get("error") is None else str(payload.get("error")),
        attempt_count=int(payload.get("attempt_count") or 0),
        metadata=dict(payload.get("metadata") or {}),
        created_at=float(payload["created_at"]),
        updated_at=float(payload["updated_at"]),
        expires_at=None if payload.get("expires_at") is None else float(payload["expires_at"]),
    )


def _decision_from_quota(payload: Mapping[str, Any]) -> RateLimitDecision:
    raw_buckets = payload.get("buckets") or []
    decisions = tuple(
        RateLimitDecision(
            allowed=bool(item["allowed"]),
            key=str(item["key"]),
            remaining=float(item["remaining"]),
            retry_after=float(item["retry_after"]),
            capacity=float(item["capacity"]),
            refill_rate=float(item["refill_rate"]),
            dimension=None if item.get("dimension") is None else str(item["dimension"]),
            rule_id=None if item.get("rule_id") is None else str(item["rule_id"]),
        )
        for item in raw_buckets
    )
    if not decisions:
        return RateLimitDecision(
            allowed=True,
            key="",
            remaining=float("inf"),
            retry_after=0.0,
            capacity=float("inf"),
            refill_rate=float("inf"),
        )
    rejected = next((item for item in decisions if not item.allowed), None)
    return _summarize_decisions(rejected is None, decisions, rejected)


def _dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
