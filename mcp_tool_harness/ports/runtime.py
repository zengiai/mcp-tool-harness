"""Runtime ports for idempotency, quota, and in-process circuit state."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Mapping, Protocol, Sequence

if TYPE_CHECKING:
    from mcp_tool_harness.runtime.idempotency import IdempotencyDecision, IdempotencyRecord
    from mcp_tool_harness.runtime.limiter import RateLimitDecision


@dataclass(frozen=True)
class QuotaBucketSpec:
    """One dimension of a multi-bucket token acquisition.

    ``bucket_id`` is the stable storage key. It already includes the rule id,
    dimension, capacity, refill rate, and rendered key, so a rule change does
    not reuse the previous bucket.
    """

    bucket_id: str
    key: str
    capacity: float
    refill_rate: float
    dimension: str | None = None
    rule_id: str | None = None


class IdempotencyStore(Protocol):
    async def start(
        self,
        key: str,
        *,
        ttl: float | None = None,
        fingerprint: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> IdempotencyDecision:
        ...

    async def complete(self, key: str, result: Any = None) -> IdempotencyRecord:
        ...

    async def fail(self, key: str, error: BaseException | str) -> IdempotencyRecord:
        ...

    async def get(self, key: str) -> IdempotencyRecord | None:
        ...


class QuotaStore(Protocol):
    async def try_acquire_all(
        self,
        buckets: Sequence[QuotaBucketSpec],
        cost: float,
    ) -> RateLimitDecision:
        """Refill and charge every bucket, or charge none of them.

        The returned decision matches ``MultiDimensionalRateLimiter._try_acquire_all``:
        nested per-bucket decisions plus a summary. A rejected dimension leaves
        every bucket's token count unchanged aside from refill math.
        """


class CircuitBreakerPort(Protocol):
    """In-process circuit breaker. Do not persist this state."""

    async def allow_request(self) -> bool:
        ...

    async def before_call(self) -> None:
        ...

    async def record_success(self) -> None:
        ...

    async def record_failure(self) -> None:
        ...

    async def call(self, func: Any, *args: Any, timeout: float | None = None, **kwargs: Any) -> Any:
        ...

    async def snapshot(self) -> dict[str, Any]:
        ...


class CircuitBreakerRegistryPort(Protocol):
    """In-process breaker lookup. Do not persist this state."""

    async def get(self, name: str, config: Any = None) -> Any:
        ...

    async def snapshot(self) -> dict[str, dict[str, Any]]:
        ...
