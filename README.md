# MCP Tool Harness

English | [中文](README.zh.md)

MCP Tool Harness is a governance gateway for internal agent tool access. The lightweight Python SDK is only the entry point. The product registers local functions, internal HTTP/RPC capabilities, and remote MCP servers under one policy, approval, rate-limit, circuit-breaker, idempotency, audit, and observability path.

Use it as:

- The single entry agents use to call internal tools
- A registry and discovery point for many MCP servers and business domains
- The policy, human-approval, and audit layer in front of high-risk tools
- The gate before trade, inventory, marketing, payment, or risk systems are exposed to agents
- The adapter layer for LangChain, LlamaIndex, OpenAI Agents SDK, AutoGen, CrewAI, and Semantic Kernel

The core stays Python-stdlib first. Memory implementations are the default, and every store is replaceable. In production, swap in the database, Redis, config service, monitoring stack, and approval system you already run.

## Capabilities

| Area | What is implemented | Why it matters |
| --- | --- | --- |
| Registry | Identity is `server_id + tool_name + version`, plus schema hash, enablement, and a TTL cache | Stops silent schema drift and isolates tools that share a name across MCP servers |
| Lifecycle | `discovered`, `schema_review`, `policy_bound`, `canary`, `enabled`, `retired` | A tool is not callable just because it was discovered |
| Policy | `ToolPolicy`, agent allow and deny lists, risk levels L0–L3, approval for high risk | The model's intent is not trusted by default |
| Config | YAML load, MCP server load, file polling into the registry | Policy stays out of code. A later config service only has to implement `PolicyConfigSource` |
| Runtime protection | Schema check, timeout, rate limit, circuit breaker, idempotency | Slow tools, bad arguments, and retries stay off the downstream system |
| Quotas | tenant, agent, tool, server, and custom key templates | Isolate hot traffic by tenant, agent, campaign, or order |
| Domains | A data plane can serve `trade`, `payment`, or `risk` | Those domains do not share one process |
| MCP | stdio, SSE, Streamable HTTP, in-memory transport, discovery | Local and remote MCP servers use the same client |
| Audit | Call records, JSON Lines audit and metrics, `request_id` / `trace_id` | A production call can be replayed and traced |
| Adapters | LangChain, LlamaIndex, OpenAI Agents SDK, AutoGen, CrewAI, Semantic Kernel | Govern a tool once and reuse it across frameworks |
| HTTP | Optional FastAPI app, REST invoke, MCP JSON-RPC at `/mcp` | Platforms can call over HTTP or MCP |
| Planes | Data plane reads a snapshot. Control plane writes the catalog | Invoke traffic does not write the catalog |

## Call path

The zero-config SDK, `POST /tools/{name}/invoke`, and `POST /mcp` all enter `core.gateway.ToolGateway`. `http` and `https` are not a separate downstream executor. They are MCP Streamable HTTP, created with `MCPClient.from_streamable_http`. Remote tools still use only stdio, SSE, and Streamable HTTP.

```mermaid
flowchart LR
    SDK["In-process SDK"] --> Shell["server.ToolGateway"]
    REST["POST /tools/name/invoke"] --> Shell
    MCPEntry["POST /mcp"] --> Shell
    Shell --> Core["core.ToolGateway"]
    Core --> Schema["Schema validation"]
    Schema --> Limit["Rate limit"]
    Limit --> Policy["Policy and approval"]
    Policy --> Life["Lifecycle gate"]
    Life --> Idem["Idempotency"]
    Idem --> Protect["Timeout and circuit"]
    Protect --> MCP["MCP client"]
    MCP --> Local["InMemoryTransport local function"]
    MCP --> Stdio["stdio"]
    MCP --> SSE["SSE"]
    MCP --> HTTPS["HTTPS streamable HTTP"]
    Core --> Audit["Audit and metrics"]
```

Order of a call:

1. Validate `input_schema` locally. Invalid arguments never reach the downstream system and do not count toward the circuit breaker.
2. Apply the rate limit. The zero-config path keeps its fixed window. The enterprise path keeps `PolicyAwareRateLimiter`. The two limiters are not merged, and the limit runs before approval and idempotent replay.
3. Evaluate policy and approval. A deny or an approval requirement does not count toward the circuit breaker. A pending approval returns immediately and does not call MCP.
4. Check the lifecycle. Only `enabled` tools run for every caller. `canary` tools run only for listed tenants or principals.
5. Honor an explicit idempotency key. A call without a key is not deduplicated.
6. Call MCP under the timeout and circuit breaker. Local functions go through `InMemoryTransport`. Remote calls use stdio, SSE, or Streamable HTTP.
7. Normalize the result, then write metrics and audit. An audit write failure does not change the tool result.

## State

The default process keeps the catalog, policies, approvals, quotas, circuit-breaker state, and idempotency records in memory. Audit and metrics still append to local JSON Lines files, `logs/tool-audit.jsonl` and `logs/tool-metrics.jsonl`.

Optional stores move part of that state out of the process. SQLite uses the standard library. Redis is not a required dependency.

- SQLite stores tools, MCP servers, policies, and approval tasks. A different `schema_hash` for the same `server_id + name + version` is still rejected by `Registry`. SQL does not carry a second overwrite rule.
- Redis stores quotas and idempotency. One script refills and charges every quota dimension, or charges none of them. The same idempotency key with a different fingerprint returns `fingerprint_mismatch` and does not replace the stored record. The `redis` package is imported only when a Redis store is constructed.
- Circuit-breaker state stays in the process. It is not written to SQLite or Redis.
- `transport: http` and `https` still enter `MCPClient.from_streamable_http`.

```python
from mcp_tool_harness.core import Registry
from mcp_tool_harness.runtime import MultiDimensionalRateLimiter, RedisIdempotencyStore, RedisRateLimitStore
from mcp_tool_harness.storage import (
    SqliteApprovalRepository,
    SqliteGovernanceStore,
    SqlitePolicyRepository,
    SqliteToolRepository,
    SqliteToolServerRepository,
)

store = SqliteGovernanceStore("harness.sqlite")
registry = Registry(
    tool_repository=SqliteToolRepository(store),
    server_repository=SqliteToolServerRepository(store),
    policy_repository=SqlitePolicyRepository(store),
)
approvals = SqliteApprovalRepository(store)
limiter = MultiDimensionalRateLimiter(
    quota_store=RedisRateLimitStore(url="redis://localhost:6379/0"),
)
idempotency = RedisIdempotencyStore(url="redis://localhost:6379/0")
```

Without these objects, `Registry` and `core.gateway.ToolGateway` keep the in-memory limiter, circuit breaker, and idempotency store. The zero-config `server.ToolGateway` also keeps that default. The default test suite does not connect to Redis. The real Redis test runs only when `MCP_TOOL_HARNESS_REDIS_URL` is set.

## Data plane and control plane

Library mode and the zero-config SDK ignore the block below. The two processes share one SQLite file. They do not require Redis, Nacos, Apollo, or etcd.

```yaml
tool_harness:
  state:
    sqlite_path: ./harness.sqlite3
  snapshot:
    poll_interval_seconds: 30
  domain: trade
```

`domain` is optional. Leave it out and the data plane sees every tool. Set it to `trade`, `payment`, or `risk` to run that domain in its own process.

Data plane:

```bash
python -m mcp_tool_harness --role data --config harness.yaml
```

It builds `core.gateway.ToolGateway` and serves calls from an in-memory snapshot. The hot path does not read SQLite. Routes are `GET /health`, `GET /tools`, `POST /tools/{name}/invoke`, and `POST /mcp`. `name` may be `server_id/tool_name`. Local functions and stdio MCP servers live only in this process. Remote MCP still leaves through the `MCPClient` created here. `GET /console` stays unauthenticated and reads the local gateway plus local JSONL files.

Control plane:

```bash
MCP_TOOL_HARNESS_CONTROL_TOKEN=... python -m mcp_tool_harness.control --config harness.yaml
```

Every read and write requires `Authorization: Bearer`. The token comes only from `MCP_TOOL_HARNESS_CONTROL_TOKEN`. It is not written to the audit sink, logs, or error bodies. A successful write increments the SQLite revision. The data plane compares that revision every `snapshot.poll_interval_seconds` (30 seconds by default) and skips the reload when it has not changed. If the store cannot be read, the data plane keeps the last snapshot.

| Method | Path | Effect |
| --- | --- | --- |
| POST | `/servers` | Register an MCP server |
| POST | `/servers/{server_id}/enable` | Enable a server |
| POST | `/servers/{server_id}/disable` | Disable a server. After refresh, the data plane stops calling it |
| POST | `/tools` | Register a tool. A different `schema_hash` for the same identity returns 409 |
| POST | `/tools/{tool_id}/lifecycle` | Move the lifecycle. An illegal move returns 409 and does not call MCP |
| POST | `/policies` | Publish a policy and keep the previous snapshot |
| POST | `/policies/rollback` | Restore the previous policy snapshot and increment the revision |
| POST | `/approvals` | Create an approval task |
| POST | `/approvals/{approval_id}/approve` | Approve. This opens the gate only. It does not replace the downstream transaction |
| POST | `/approvals/{approval_id}/reject` | Reject. Later calls stay denied |
| GET | `/tools`, `/policies`, `/approvals`, `/revision` | Read model for the console |
| GET | `/console` | Read-only control page. It also requires the bearer token |

## Tool lifecycle

New and historical tools default to `enabled`, so an existing registration stays callable. The state is stored on the tool JSON. Old rows with no field are read as `enabled`.

Allowed moves:

| From | To |
| --- | --- |
| `discovered` | `schema_review` |
| `schema_review` | `policy_bound`, and only when a matching enabled policy already exists |
| `policy_bound` | `canary` or `enabled` |
| `canary` | `enabled` or `retired` |
| `enabled` | `canary` or `retired` |
| `retired` | `discovered` |

Any other move returns HTTP 409. The `schema_hash` must stay the same. Moving to `canary` records `canary_tenants` and `canary_principals` from the body.

```bash
curl -X POST http://127.0.0.1:8000/tools/tool_trade_coupon_reserve/lifecycle \
  -H "Authorization: Bearer $MCP_TOOL_HARNESS_CONTROL_TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{
    "to": "canary",
    "canary_tenants": ["tenant-a"],
    "canary_principals": ["coupon-agent"]
  }'
```

On the data plane:

- `enabled` runs for every authorized caller.
- `canary` runs only when `tenant_id` or `principal` is in those lists. Anyone else is denied and MCP is not called.
- Every other state is denied before MCP.

The data plane sees the new state on the next snapshot refresh, not in the middle of the current hot path.

## Business domains

Tag a tool with `metadata.domain`. A data plane configured with `domain: trade` drops tools tagged `payment` or `risk`. A tool with no domain tag remains visible on every data plane. A server is dropped only when every tool it owned was dropped. The control plane keeps one catalog for all three domains. Start one data-plane process per domain. There is no supervisor that launches them.

A call for a tool that this data plane filtered out is a 404. MCP is not called.

## Install

From GitHub:

```bash
python -m pip install "git+https://github.com/zengiai/mcp-tool-harness.git"
```

From a local checkout:

```bash
python -m pip install .
```

Install the optional HTTP server dependencies when you want to serve the API:

```bash
python -m pip install fastapi uvicorn
```

The test extra includes `pytest`, `fastapi`, and `httpx`. HTTP serving stays out of the main dependency:

```bash
python -m pip install ".[test]"
```

Install PyYAML if you want full YAML syntax. Without it, the package uses a small built-in subset parser:

```bash
python -m pip install pyyaml
```

## Quick start

The lightweight gateway fits a local check, a single-process wrapper, or a demo.

```python
from mcp_tool_harness.server import ToolGateway

gateway = ToolGateway(default_rate_limit_per_minute=120, default_timeout_ms=500)


def add(left: int, right: int) -> dict[str, int]:
    return {"value": left + right}


gateway.register_tool(
    "math.add",
    add,
    description="Add two integers",
    input_schema={
        "type": "object",
        "properties": {
            "left": {"type": "integer"},
            "right": {"type": "integer"},
        },
        "required": ["left", "right"],
    },
    timeout_ms=200,
)

response = gateway.invoke(
    "math.add",
    {"left": 1, "right": 2},
    principal="agent-a",
    request_id="req-001",
)

print(response.result)
```

Output:

```python
{"value": 3}
```

## Enterprise gateway

Use `Registry` for tools and policies, `PolicyAwareSecurity` for permission and risk, `PolicyAwareRateLimiter` for multi-dimensional quotas, and an MCP client for the real call.

```python
import asyncio

from mcp_tool_harness.core import (
    PolicyAwareSecurity,
    Registry,
    RiskLevel,
    ToolCallContext,
    ToolPolicy,
    ToolSpec,
)
from mcp_tool_harness.core.gateway import ToolGateway
from mcp_tool_harness.mcp import InMemoryTransport, MCPClient
from mcp_tool_harness.runtime import InMemoryIdempotencyStore, PolicyAwareRateLimiter


async def main() -> None:
    registry = Registry(cache_ttl_seconds=30)

    await registry.register_tool(
        ToolSpec(
            server_id="trade-mcp",
            name="coupon.reserve",
            description="Reserve coupon inventory before order submit",
            input_schema={
                "type": "object",
                "properties": {
                    "campaign_id": {"type": "string"},
                    "order_id": {"type": "string"},
                },
                "required": ["campaign_id", "order_id"],
            },
            metadata={"domain": "trade"},
        ),
        policy=ToolPolicy(
            server_id="trade-mcp",
            tool_name="coupon.reserve",
            allowed_agents=frozenset({"coupon-agent", "risk-agent"}),
            risk_level=RiskLevel.L1,
            timeout_ms=300,
            rate_limits=(
                {
                    "dimension": "tenant_tool",
                    "capacity": 1000,
                    "refill_rate": 20,
                },
                {
                    "dimension": "custom",
                    "key_template": "tenant:{tenant_id}:campaign:{args.campaign_id}",
                    "capacity": 100,
                    "refill_rate": 2,
                },
            ),
        ),
    )

    transport = InMemoryTransport()
    transport.add_tool(
        "coupon.reserve",
        lambda args: {
            "campaign_id": args["campaign_id"],
            "order_id": args["order_id"],
            "reserved": True,
        },
    )

    security = PolicyAwareSecurity(registry)
    gateway = ToolGateway(
        registry=registry,
        security=security,
        limiter=PolicyAwareRateLimiter(security=security),
        idempotency_store=InMemoryIdempotencyStore(default_ttl=600),
        mcp_client=MCPClient.with_mock(transport),
        default_timeout_ms=3_000,
    )

    result = await gateway.invoke(
        "trade-mcp/coupon.reserve",
        {"campaign_id": "C-2026", "order_id": "O-1001"},
        ToolCallContext(
            request_id="req-001",
            principal="coupon-agent",
            server_id="trade-mcp",
            tool_name="coupon.reserve",
            tenant_id="tenant-a",
            trace_id="trace-001",
            idempotency_key="coupon:C-2026:O-1001",
        ),
    )

    print(result.success)
    print(result.output)


asyncio.run(main())
```

Harness does not run a distributed transaction across services. It governs the call and normalizes the result. Inventory reservation, coupon redemption, and payment refund stay inside the downstream service, with that service's own transaction, idempotency, and compensation.

## Policy files

Load policies from YAML into a registry. A config service later only has to implement the same `PolicyConfigSource` contract. `PollingYamlConfigSource` calls `apply_to` when the file mtime or content hash changes, and leaves the registry alone when it does not.

```yaml
tool_harness:
  version: trade-policy-v1
  global_tool_policy:
    risk_level: l1
    allowed_agents: ["*"]
    timeout_ms: 500
    rate_limits:
      - dimension: tenant_tool
        capacity: 2000
        refill_rate: 40

  policies:
    - server_id: trade-mcp
      tool_name: coupon.reserve
      risk_level: l1
      allowed_agents: [coupon-agent, risk-agent]
      timeout_ms: 300
      rate_limits:
        - dimension: tenant_tool
          capacity: 1000
          refill_rate: 20
        - dimension: custom
          key_template: "tenant:{tenant_id}:campaign:{args.campaign_id}"
          capacity: 100
          refill_rate: 2

    - server_id: payment-mcp
      tool_name: payment.refund
      risk_level: l2
      require_approval: true
      allowed_agents: [finance-agent]
      timeout_ms: 800
      rate_limits:
        - dimension: custom
          key_template: "tenant:{tenant_id}:order:{args.order_id}"
          capacity: 1
          refill_rate: 0.01
```

`global_tool_policy` becomes a global `ToolPolicy` with `tool_name: "*"` and no `server_id`. If the block is absent, the static defaults on `ToolPolicy` stay in effect. No extra global policy is synthesized. Policies do not inherit field by field. The most specific match wins: `server_id + tool_name`, then `tool_name`, then `server_id + "*"`, then `global_tool_policy`. Inside `policies`, `mcp_service` is an alias for `server_id`.

```python
from mcp_tool_harness.config import YamlConfigSource
from mcp_tool_harness.core import Registry

registry = Registry(cache_ttl_seconds=0)
source = YamlConfigSource("tool-policy.yaml")

await source.apply_to(registry)
```

Call `apply_to()` again after a policy change. `Registry` caches with a TTL. Set `cache_ttl_seconds` to `0` when a test or admin path must see the write immediately.

## MCP servers

Declare MCP servers in YAML and register the tools they expose.

```yaml
tool_harness:
  mcp_servers:
    - server_id: inventory-mcp
      transport: streamable_http
      url: https://inventory.example.com/mcp
      headers:
        Authorization: Bearer ${INVENTORY_TOKEN}
      timeout_ms: 1000

    - server_id: local-risk
      transport: stdio
      command: python
      args: ["-m", "risk_mcp_server"]
      cwd: /srv/risk
```

```python
from mcp_tool_harness.config import YamlConfigSource
from mcp_tool_harness.core import PolicyAwareSecurity, Registry
from mcp_tool_harness.core.gateway import ToolGateway
from mcp_tool_harness.runtime import PolicyAwareRateLimiter

registry = Registry()
source = YamlConfigSource("mcp-servers.yaml")
bootstrap = await source.discover_mcp_to(registry)

security = PolicyAwareSecurity(registry)
gateway = ToolGateway(
    registry=registry,
    security=security,
    limiter=PolicyAwareRateLimiter(security=security),
    mcp_client=bootstrap.router,
)
```

Address a tool on a specific server as `server_id/tool_name`:

```python
result = await gateway.invoke(
    "inventory-mcp/inventory.query",
    {"sku_id": "SKU-1001"},
    context,
)
```

## Runtime protection

### Schema

`input_schema` is checked before the downstream call. Missing or mistyped arguments fail inside the gateway.

### Quotas

`MultiDimensionalRateLimiter` charges every dimension together. If one dimension is short, none of them is charged.

Dimensions:

- `tool`
- `agent`
- `tenant`
- `agent_tool`
- `tenant_tool`
- `server_tool`
- `custom`

A custom key can read the context and the arguments:

```python
{
    "dimension": "custom",
    "key_template": "tenant:{tenant_id}:order:{args.order_id}",
    "capacity": 1,
    "refill_rate": 0.01,
}
```

### Timeout and circuit breaker

`ToolPolicy.timeout_ms` wins over the gateway default. On the zero-config path, a tool with no timeout uses a 365-day sentinel so the core gateway's 3000 ms default does not apply. A tool-level or gateway-level timeout still wins. The circuit breaker wraps only the downstream MCP call. Schema, auth, and policy failures do not mark the downstream system unhealthy.

### Idempotency

Pass `idempotency_key` and configure `idempotency_store`. A repeated call returns the completed result. The built-in store fingerprints the tool name, arguments, and caller. Reusing one key with different request data returns `fingerprint_mismatch`. Treat that as a rejection or an alert. An empty string is not an explicit key. The core treats it as an automatic key.

### Approval

`risk_level` of `l2` or higher, or `require_approval: true`, asks for approval. The gateway does not sleep until `expires_at` or `timeout_ms`.

- No approval center, or an explicit rejection: status `denied`, error `APPROVAL_REJECTED`. MCP is not called. L2 and above stay denied when no center is configured.
- Not decided yet: status `pending_approval`, error `APPROVAL_PENDING`. MCP is not called. If `expires_at` is later than this call's timeout budget, the result is still pending. The call does not wait out the budget.
- The zero-config SDK raises `ApprovalRequiredError`. The HTTP status is 202.
- Approving a task only opens the gate. The downstream service still owns its transaction.

## Audit and metrics

Built-in pieces:

- `AsyncAuditLogger`
- `InMemoryAuditSink`
- `JsonLinesAuditSink`
- `InMemoryMetrics`
- `Tracer`

`ToolGateway` accepts `audit` and `metrics`. After a call it records status, latency, error code, and context. With no explicit `audit`, the core gateway writes `logs/tool-audit.jsonl`. Override the path with `MCP_TOOL_HARNESS_AUDIT_LOG_PATH`. `ToolPolicy.audit_enabled=false` skips the audit write for that policy and does not change metrics or the tool result. With no explicit `metrics`, the core gateway writes `logs/tool-metrics.jsonl`. Override the path with `MCP_TOOL_HARNESS_METRICS_LOG_PATH`.

```python
from mcp_tool_harness.core.audit import JsonLinesAuditSink, AsyncAuditLogger
from mcp_tool_harness.observability import get_metrics

audit = AsyncAuditLogger(sinks=[JsonLinesAuditSink("logs/tool-audit.jsonl")])
metrics = get_metrics()

gateway = ToolGateway(
    registry=registry,
    security=security,
    limiter=limiter,
    mcp_client=mcp_client,
    audit=audit,
    metrics=metrics,
)
```

Watch at least:

- Tool-call QPS
- Success and error rate
- P95 and P99 latency
- Rate-limit hits
- Circuit openings
- Approval denials
- Downstream MCP timeouts

## HTTP service

`app.py`:

```python
from mcp_tool_harness.server import ToolGateway, create_app

gateway = ToolGateway()
gateway.register_tool(
    "text.echo",
    lambda text: {"text": text},
    input_schema={
        "type": "object",
        "properties": {"text": {"type": "string"}},
        "required": ["text"],
    },
)

app = create_app(gateway)
```

Start it:

```bash
uvicorn app:app --host 127.0.0.1 --port 8000
```

List tools:

```bash
curl http://127.0.0.1:8000/tools
```

Open the local console:

```text
http://127.0.0.1:8000/console
```

The console has three sidebar pages:

- Tool: tools registered in this process.
- Chain: call chains aggregated from the audit JSONL.
- Metrics: call counts, status mix, and latency from the metrics JSONL.

This console has no authentication. Keep it on a trusted network, or put your own access control in front of it. The page assets live in `mcp_tool_harness/server/console/` as `index.html`, `console.css`, and `console.js`.

Invoke a tool:

```bash
curl -X POST http://127.0.0.1:8000/tools/text.echo/invoke \
  -H 'Content-Type: application/json' \
  -d '{
    "arguments": {"text": "hello"},
    "principal": "agent-a",
    "request_id": "req-001"
  }'
```

## MCP JSON-RPC

The same HTTP server exposes `/mcp`.

List tools:

```bash
curl -X POST http://127.0.0.1:8000/mcp \
  -H 'Content-Type: application/json' \
  -d '{
    "jsonrpc": "2.0",
    "id": "list-001",
    "method": "tools/list"
  }'
```

Call a tool:

```bash
curl -X POST http://127.0.0.1:8000/mcp \
  -H 'Content-Type: application/json' \
  -d '{
    "jsonrpc": "2.0",
    "id": "call-001",
    "method": "tools/call",
    "params": {
      "name": "text.echo",
      "arguments": {"text": "hello"},
      "principal": "agent-a"
    }
  }'
```

## Framework adapters

| Framework | Module |
| --- | --- |
| LangChain | `mcp_tool_harness.adapters.langchain` |
| LlamaIndex | `mcp_tool_harness.adapters.llamaindex` |
| OpenAI Agents SDK | `mcp_tool_harness.adapters.openai_agents` |
| AutoGen | `mcp_tool_harness.adapters.autogen` |
| CrewAI | `mcp_tool_harness.adapters.crewai` |
| Semantic Kernel | `mcp_tool_harness.adapters.semantic_kernel` |

OpenAI Agents SDK:

```python
from mcp_tool_harness.adapters.openai_agents import (
    to_openai_agents_tool,
    to_openai_tool_schema,
)
from mcp_tool_harness.mcp.discovery import ToolSpec

spec = ToolSpec(
    name="text.echo",
    description="Echo input text",
    input_schema={
        "type": "object",
        "properties": {"text": {"type": "string"}},
        "required": ["text"],
    },
)

tool_schema = to_openai_tool_schema(spec)
tool = to_openai_agents_tool(harness_client, spec)
```

## Try a tool with DeepSeek

Build a gateway:

```python
from mcp_tool_harness.agent import create_deepseek_agent
from mcp_tool_harness.server import ToolGateway

gateway = ToolGateway(default_rate_limit_per_minute=120, default_timeout_ms=2_000)

gateway.register_tool(
    "math.add",
    lambda left, right: {"value": left + right},
    description="Add two integers",
    input_schema={
        "type": "object",
        "properties": {
            "left": {"type": "integer"},
            "right": {"type": "integer"},
        },
        "required": ["left", "right"],
    },
)

agent = create_deepseek_agent(
    gateway,
    base_url="https://api.deepseek.com",
    api_key="<your-api-key>",
    model="deepseek-chat",
)

result = agent.run("Use the tool to add 12 and 30")
print(result.content)
print([item.to_dict() for item in result.tool_invocations])
```

Or run the built-in demo tools:

```bash
export DEEPSEEK_API_KEY="<your-api-key>"
export DEEPSEEK_BASE_URL="https://api.deepseek.com"
export DEEPSEEK_MODEL="deepseek-chat"

python -m mcp_tool_harness.agent.deepseek "Use the tool to add 12 and 30" --show-tool-results
```

## Errors and statuses

SDK and lightweight HTTP errors:

| Error | When |
| --- | --- |
| `ToolNotFoundError` | The tool is not registered, or this data plane filtered it out |
| `ToolInputValidationError` | Arguments do not match `input_schema` |
| `PermissionDeniedError` | Policy denied the caller, or the lifecycle gate refused the call |
| `ApprovalRequiredError` | The tool is waiting for approval. HTTP status 202 |
| `RateLimitExceededError` | A quota was exhausted |
| `CircuitOpenError` | The circuit is open after repeated downstream failures |
| `IdempotencyConflictError` | The same idempotency key was reused with different request data |
| `ToolTimeoutError` | The tool timed out |
| `ToolExecutionError` | The tool handler raised |

Normalized gateway statuses:

| Status | Meaning |
| --- | --- |
| `succeeded` | The call finished |
| `failed` | The handler or the downstream call failed |
| `denied` | Policy, approval, canary, or lifecycle denied the call |
| `pending_approval` | Approval is not decided. MCP was not called |
| `rate_limited` | A quota rejected the call |
| `circuit_open` | The circuit breaker is open |

## Production boundaries

- The default in-memory registry, limiter, and idempotency store fit one process and tests. Shared governance across instances needs an external store or a central service.
- Harness does not own the business transaction. Write tools must keep their own local transaction, idempotency, compensation, and reconciliation.
- Approval exposes the gate and the safe default. Connect it to the company approval flow and tie the decision to the audit record.
- Metrics, audit, and trace have basic sinks. Send them to Prometheus, OpenTelemetry, ELK, or the stack you already run.
- Load-test quotas and timeouts for trade, inventory, payment, and refund tools before agents can call them.
- Run `trade`, `payment`, and `risk` as separate data-plane processes. The package does not start those processes for you.
