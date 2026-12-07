"""Pure decisions shared by the in-process Redis double and the Lua scripts.

The Lua in ``redis_stores`` encodes the same rules. A fingerprint mismatch
does not write. A quota acquire charges every bucket or none of them.
Refill that is not followed by a charge does not need to be persisted: the
next refill is computed from the last charged state.
"""

from __future__ import annotations

from typing import Any, Mapping

from mcp_tool_harness.ports.runtime import QuotaBucketSpec


def apply_idempotency_command(existing: dict[str, Any] | None, command: Mapping[str, Any]) -> dict[str, Any]:
    """Return the JSON response for one idempotency operation.

    ``write`` tells the caller to replace the stored record. ``delete`` drops
    the key. When ``write`` is false the stored record is left untouched.
    """

    now = float(command["now"])
    op = str(command["op"])
    expired = _expired(existing, now)
    current = None if expired else existing

    if op == "get":
        if current is None:
            return {"kind": "none", "write": expired, "delete": expired, "record": None}
        return {"kind": "record", "write": False, "delete": False, "record": current}

    if op in {"complete", "fail"}:
        if current is None:
            return {"kind": "error", "error": "missing", "write": expired, "delete": expired, "record": None}
        updated = dict(current)
        updated["updated_at"] = now
        if op == "complete":
            updated["status"] = "completed"
            updated["result"] = command.get("result")
            updated["error"] = None
        else:
            updated["status"] = "failed"
            updated["error"] = None if command.get("error") is None else str(command.get("error"))
        return {"kind": "record", "write": True, "delete": False, "record": updated}

    if op != "start":
        raise ValueError(f"unsupported idempotency op: {op}")

    if current is not None:
        existing_fingerprint = current.get("fingerprint")
        fingerprint = command.get("fingerprint")
        if _present(existing_fingerprint) and _present(fingerprint) and existing_fingerprint != fingerprint:
            return _decision(current, False, False, False, "fingerprint_mismatch", write=False)
        status = str(current.get("status") or "")
        if status == "completed":
            return _decision(current, False, True, False, "completed_replay", write=False)
        if status == "in_progress":
            return _decision(current, False, False, True, "already_in_progress", write=False)
        if status == "failed" and not bool(command.get("retry_failed")):
            return _decision(current, False, False, False, "failed_not_retryable", write=False)
        if status == "failed" and int(current.get("attempt_count") or 0) >= int(command["max_attempts"]):
            return _decision(current, False, False, False, "failed_retry_exhausted", write=False)

    attempt_count = 1
    created_at = now
    if current is not None and str(current.get("status") or "") == "failed":
        attempt_count = int(current.get("attempt_count") or 0) + 1
        created_at = float(current["created_at"])

    ttl = float(command["ttl"])
    record = {
        "key": str(command["key"]),
        "status": "in_progress",
        "fingerprint": command.get("fingerprint"),
        "result": None,
        "error": None,
        "attempt_count": attempt_count,
        "metadata": dict(command.get("metadata") or {}),
        "created_at": created_at,
        "updated_at": now,
        "expires_at": now + ttl,
    }
    return _decision(record, True, False, False, "accepted", write=True)


def plan_quota_acquire(
    buckets: tuple[QuotaBucketSpec, ...] | list[QuotaBucketSpec],
    states: Mapping[str, Mapping[str, Any]],
    cost: float,
    now: float,
) -> dict[str, Any]:
    """Plan one all-or-nothing token-bucket charge.

    ``states`` maps bucket id to ``{"tokens", "updated_at"}``. Missing state
    starts full. The returned ``writes`` map is empty when any dimension
    rejects, so the caller persists nothing on a partial failure.
    """

    if cost <= 0:
        raise ValueError("cost must be positive")

    ordered = tuple(sorted(buckets, key=lambda item: item.bucket_id))
    planned: list[dict[str, Any]] = []
    rejected = False
    for spec in ordered:
        state = states.get(spec.bucket_id)
        if state is None:
            tokens = float(spec.capacity)
        else:
            elapsed = max(0.0, now - float(state["updated_at"]))
            tokens = min(float(spec.capacity), float(state["tokens"]) + elapsed * float(spec.refill_rate))
        allowed = tokens >= cost
        if allowed:
            remaining = tokens - cost
            retry_after = 0.0
        else:
            rejected = True
            remaining = tokens
            retry_after = (cost - tokens) / float(spec.refill_rate)
        planned.append(
            {
                "allowed": allowed,
                "key": spec.key,
                "remaining": remaining,
                "retry_after": retry_after,
                "capacity": float(spec.capacity),
                "refill_rate": float(spec.refill_rate),
                "dimension": spec.dimension,
                "rule_id": spec.rule_id,
                "bucket_id": spec.bucket_id,
                "tokens_after_refill": tokens,
                "updated_at": now,
            }
        )

    writes: dict[str, dict[str, float]] = {}
    if not rejected:
        writes = {
            item["bucket_id"]: {
                "tokens": float(item["tokens_after_refill"]) - cost,
                "updated_at": float(item["updated_at"]),
            }
            for item in planned
        }
    return {
        "allowed": not rejected,
        "buckets": [
            {
                "allowed": item["allowed"],
                "key": item["key"],
                "remaining": item["remaining"],
                "retry_after": item["retry_after"],
                "capacity": item["capacity"],
                "refill_rate": item["refill_rate"],
                "dimension": item["dimension"],
                "rule_id": item["rule_id"],
            }
            for item in planned
        ],
        "writes": writes,
    }


def _decision(
    record: dict[str, Any],
    accepted: bool,
    replay: bool,
    in_progress: bool,
    reason: str,
    *,
    write: bool,
) -> dict[str, Any]:
    return {
        "kind": "decision",
        "write": write,
        "delete": False,
        "accepted": accepted,
        "replay": replay,
        "in_progress": in_progress,
        "reason": reason,
        "record": record,
    }


def _expired(record: dict[str, Any] | None, now: float) -> bool:
    if record is None:
        return False
    expires_at = record.get("expires_at")
    return expires_at is not None and now >= float(expires_at)


def _present(value: Any) -> bool:
    return value is not None and value != ""
