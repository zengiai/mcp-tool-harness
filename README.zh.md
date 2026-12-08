# MCP Tool Harness

[English](README.md) | 中文

MCP Tool Harness 是面向企业内部 Agent 工具接入的治理网关。轻量 Python SDK 只是接入入口。它把本地函数、内部 HTTP/RPC 能力和远程 MCP Server 收进同一套策略、审批、限流、熔断、幂等、审计和可观测路径。

适合作为：

- Agent 调用内部工具的统一入口
- 多个 MCP Server、多个业务域的注册与发现点
- 高风险工具前面的策略、人工审批和审计层
- 交易、库存、营销、支付、风控暴露给 Agent 之前的治理层
- LangChain、LlamaIndex、OpenAI Agents SDK、AutoGen、CrewAI、Semantic Kernel 的适配层

核心保持 Python 标准库优先。默认是内存实现，存储都可以替换。生产环境换上已有的数据库、Redis、配置服务、监控和审批系统即可。

## 能力

| 领域 | 已实现 | 作用 |
| --- | --- | --- |
| 注册 | 身份是 `server_id + tool_name + version`，另有 schema hash、启停和 TTL 缓存 | 避免 schema 静默漂移，并隔离开不同 MCP Server 上的同名工具 |
| 生命周期 | `discovered`、`schema_review`、`policy_bound`、`canary`、`enabled`、`retired` | 工具被发现不等于可以调用 |
| 策略 | `ToolPolicy`、Agent 允许和拒绝名单、风险等级 L0–L3、高风险审批 | 模型的调用意图不被默认信任 |
| 配置 | YAML 加载、MCP Server 加载、文件轮询写进 Registry | 策略离开代码。以后的配置中心只要实现 `PolicyConfigSource` |
| 运行时保护 | schema 校验、超时、限流、熔断、幂等 | 慢工具、坏参数和重试到不了下游 |
| 配额 | tenant、agent、tool、server 和自定义 key 模板 | 按租户、Agent、活动或订单隔离热点 |
| 业务域 | 一个数据面可以只服务 `trade`、`payment` 或 `risk` | 这些域不共用一个进程 |
| MCP | stdio、SSE、Streamable HTTP、内存 transport、发现 | 本地和远程 MCP Server 走同一个客户端 |
| 审计 | 调用记录、JSON Lines 审计和指标、`request_id` / `trace_id` | 线上调用可以回放和追踪 |
| 适配 | LangChain、LlamaIndex、OpenAI Agents SDK、AutoGen、CrewAI、Semantic Kernel | 治理一次，多个框架复用 |
| HTTP | 可选 FastAPI、REST 调用、`/mcp` 上的 MCP JSON-RPC | 平台可以用 HTTP 或 MCP 调用 |
| 平面 | 数据面读快照，控制面写目录 | 调用流量不写目录 |

## 调用路径

零配置 SDK、`POST /tools/{name}/invoke` 和 `POST /mcp` 都进入 `core.gateway.ToolGateway`。`http` 和 `https` 不是另一套下游执行器。它们是 MCP Streamable HTTP，由 `MCPClient.from_streamable_http` 创建。远程工具仍然只走 stdio、SSE 和 Streamable HTTP。

```mermaid
flowchart LR
    SDK["进程内 SDK"] --> Shell["server.ToolGateway"]
    REST["POST /tools/name/invoke"] --> Shell
    MCPEntry["POST /mcp"] --> Shell
    Shell --> Core["core.ToolGateway"]
    Core --> Schema["Schema 校验"]
    Schema --> Limit["限流"]
    Limit --> Policy["策略和审批"]
    Policy --> Life["生命周期门"]
    Life --> Idem["幂等"]
    Idem --> Protect["超时和熔断"]
    Protect --> MCP["MCP client"]
    MCP --> Local["InMemoryTransport 本地函数"]
    MCP --> Stdio["stdio"]
    MCP --> SSE["SSE"]
    MCP --> HTTPS["HTTPS streamable HTTP"]
    Core --> Audit["审计和指标"]
```

一次调用的顺序：

1. 在本地校验 `input_schema`。非法参数到不了下游，也不计入熔断。
2. 限流。零配置路径保留固定窗口。企业路径保留 `PolicyAwareRateLimiter`。两套限流不合并，而且限流发生在审批和幂等回放之前。
3. 判断策略和审批。拒绝或需要审批不计入熔断。审批还没决定时立刻返回，不调用 MCP。
4. 检查生命周期。只有 `enabled` 对所有调用方放行。`canary` 只对名单里的租户或主体放行。
5. 处理显式幂等键。没有 key 的调用不去重。
6. 在超时和熔断保护下调用 MCP。本地函数走 `InMemoryTransport`。远程调用走 stdio、SSE 或 Streamable HTTP。
7. 归一结果，再写指标和审计。审计写入失败不改变工具结果。

## 状态

默认进程把目录、策略、审批、配额、熔断和幂等留在内存里。审计和指标仍然追加到本机 JSON Lines：`logs/tool-audit.jsonl` 和 `logs/tool-metrics.jsonl`。

可选存储把其中一部分拿出进程。SQLite 使用标准库。Redis 不是必选依赖。

- SQLite 保存工具、MCP server、策略和审批单。同一个 `server_id + name + version` 遇到不同 `schema_hash` 时，仍由 `Registry` 拒绝。SQL 里没有第二套覆盖规则。
- Redis 保存配额和幂等。一条脚本对全部配额维度 refill 并扣减，任一维度不够则全部不扣。同一个幂等 key 配上不同 fingerprint 时返回 `fingerprint_mismatch`，不覆盖旧记录。只有构造 Redis 存储时才导入 `redis`。
- 熔断状态留在本进程，不进 SQLite，也不进 Redis。
- `transport: http` 和 `https` 仍然进入 `MCPClient.from_streamable_http`。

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

不注入这些对象时，`Registry` 和 `core.gateway.ToolGateway` 继续使用内存限流、熔断和幂等。零配置 `server.ToolGateway` 也保持这个默认。默认测试不连接 Redis。只有设置了 `MCP_TOOL_HARNESS_REDIS_URL` 才跑真 Redis 测试。

## 数据面和控制面

库模式和零配置 SDK 不读下面这段配置。两个进程共用一个 SQLite 文件，不要求 Redis、Nacos、Apollo 或 etcd。

```yaml
tool_harness:
  state:
    sqlite_path: ./harness.sqlite3
  snapshot:
    poll_interval_seconds: 30
  domain: trade
```

`domain` 可以省略。省略时数据面看见全部工具。设成 `trade`、`payment` 或 `risk` 时，这个域跑在自己的进程里。

数据面：

```bash
python -m mcp_tool_harness --role data --config harness.yaml
```

它组装 `core.gateway.ToolGateway`，从内存快照提供调用。热路径不读 SQLite。路由是 `GET /health`、`GET /tools`、`POST /tools/{name}/invoke` 和 `POST /mcp`。`name` 可以是 `server_id/tool_name`。本地函数和 stdio MCP 只活在这个进程里。远程 MCP 仍由这里创建的 `MCPClient` 发出。`GET /console` 继续无鉴权，读本机网关和本机 JSONL。

控制面：

```bash
MCP_TOOL_HARNESS_CONTROL_TOKEN=... python -m mcp_tool_harness.control --config harness.yaml
```

读接口和写接口都要 `Authorization: Bearer`。token 只来自 `MCP_TOOL_HARNESS_CONTROL_TOKEN`，不会写入审计、日志或错误响应。成功写入把 SQLite revision 加 1。数据面按 `snapshot.poll_interval_seconds`（默认 30 秒）比较 revision，没变就不重载。存储暂时读不到时，数据面继续用最后一份快照。

| 方法 | 路径 | 作用 |
| --- | --- | --- |
| POST | `/servers` | 注册 MCP server |
| POST | `/servers/{server_id}/enable` | 启用 server |
| POST | `/servers/{server_id}/disable` | 停用 server。刷新后数据面不再调用它 |
| POST | `/tools` | 注册工具。同身份不同 `schema_hash` 返回 409 |
| POST | `/tools/{tool_id}/lifecycle` | 迁移生命周期。非法迁移返回 409，不调用 MCP |
| POST | `/policies` | 发布策略，并保留上一份快照 |
| POST | `/policies/rollback` | 恢复上一份策略快照，revision 再加 1 |
| POST | `/approvals` | 创建审批单 |
| POST | `/approvals/{approval_id}/approve` | 通过。只打开审批门，不代替下游事务 |
| POST | `/approvals/{approval_id}/reject` | 拒绝。之后的调用仍然拒绝 |
| GET | `/tools`、`/policies`、`/approvals`、`/revision` | 控制台读模型 |
| GET | `/console` | 控制面只读页面，同样要 Bearer token |

## 工具生命周期

新工具和历史工具默认是 `enabled`，所以已有注册仍然可调用。状态写在工具 JSON 里。没有该字段的旧记录按 `enabled` 读。

允许的迁移：

| 从 | 到 |
| --- | --- |
| `discovered` | `schema_review` |
| `schema_review` | `policy_bound`，而且必须已经有一条匹配的启用策略 |
| `policy_bound` | `canary` 或 `enabled` |
| `canary` | `enabled` 或 `retired` |
| `enabled` | `canary` 或 `retired` |
| `retired` | `discovered` |

其他迁移返回 HTTP 409。`schema_hash` 必须保持不变。迁到 `canary` 时，从请求体记下 `canary_tenants` 和 `canary_principals`。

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

数据面上：

- `enabled` 对每个已授权调用方放行。
- `canary` 只在 `tenant_id` 或 `principal` 位于名单中时放行。其他人被拒绝，不调用 MCP。
- 其余状态在 MCP 之前拒绝。

数据面在下一次快照刷新时看见新状态，不在当前热路径中途切换。

## 业务域

用 `metadata.domain` 标记工具。配置了 `domain: trade` 的数据面会丢掉标记为 `payment` 或 `risk` 的工具。没有领域标记的工具在每个数据面都可见。一个 server 只有在它的工具全部被丢掉时才被丢掉。控制面仍是一份目录，收纳三个域。每个域启动一个数据面进程。包本身不会替你拉起这些进程。

这个数据面过滤掉的工具，调用结果是 404，不调用 MCP。

## 安装

从 GitHub 安装：

```bash
python -m pip install "git+https://github.com/zengiai/mcp-tool-harness.git"
```

从本地源码安装：

```bash
python -m pip install .
```

需要 HTTP 服务时再安装可选依赖：

```bash
python -m pip install fastapi uvicorn
```

测试 extra 包含 `pytest`、`fastapi` 和 `httpx`。HTTP 服务不进入主依赖：

```bash
python -m pip install ".[test]"
```

需要完整 YAML 语法时安装 PyYAML。未安装时使用内置的轻量子集解析器：

```bash
python -m pip install pyyaml
```

## 快速开始

轻量网关适合本地验证、单进程包装和 demo。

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

输出：

```python
{"value": 3}
```

## 企业级网关

用 `Registry` 维护工具和策略，用 `PolicyAwareSecurity` 做权限和风险，用 `PolicyAwareRateLimiter` 做多维配额，用 MCP client 执行真实调用。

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

Harness 不做跨服务分布式事务。它只治理调用并归一结果。库存预扣、优惠券核销和支付退款仍由下游服务保证本地事务、幂等和补偿。

## 策略文件

策略从 YAML 加载到 Registry。以后换配置中心时，只要实现同样的 `PolicyConfigSource`。`PollingYamlConfigSource` 在文件 mtime 或内容 hash 变化时调用 `apply_to`，没变化就不写 Registry。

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

`global_tool_policy` 会归一成 `tool_name: "*"`、没有 `server_id` 的全局 `ToolPolicy`。没有这段时，仍使用 `ToolPolicy` 上的静态默认值，不会额外生成全局策略。策略不是按字段继承，而是命中最具体的一条：`server_id + tool_name`，然后 `tool_name`，然后 `server_id + "*"`，最后 `global_tool_policy`。`policies` 里可以用 `mcp_service` 作为 `server_id` 的别名。

```python
from mcp_tool_harness.config import YamlConfigSource
from mcp_tool_harness.core import Registry

registry = Registry(cache_ttl_seconds=0)
source = YamlConfigSource("tool-policy.yaml")

await source.apply_to(registry)
```

策略更新后再次调用 `apply_to()`。`Registry` 带 TTL 缓存。测试或管理端要立刻看见变化时，把 `cache_ttl_seconds` 设为 `0`。

## MCP Server

在 YAML 里声明 MCP Server，并把它们暴露的工具注册进 Registry。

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

指定某个 server 上的工具时使用 `server_id/tool_name`：

```python
result = await gateway.invoke(
    "inventory-mcp/inventory.query",
    {"sku_id": "SKU-1001"},
    context,
)
```

## 运行时保护

### Schema

下游调用之前先校验 `input_schema`。缺参或类型不对会在网关内失败。

### 配额

`MultiDimensionalRateLimiter` 一次扣全部维度。任一维度不够，则一个都不扣。

维度：

- `tool`
- `agent`
- `tenant`
- `agent_tool`
- `tenant_tool`
- `server_tool`
- `custom`

自定义 key 可以引用上下文和参数：

```python
{
    "dimension": "custom",
    "key_template": "tenant:{tenant_id}:order:{args.order_id}",
    "capacity": 1,
    "refill_rate": 0.01,
}
```

### 超时和熔断

`ToolPolicy.timeout_ms` 优先于网关默认超时。零配置路径上，没有超时的工具使用 365 天哨兵，避免落到核心网关默认的 3000 毫秒。工具级和网关级超时仍然优先。熔断只包住下游 MCP 调用。schema、鉴权和策略失败不把下游标成不健康。

### 幂等

传入 `idempotency_key` 并配置 `idempotency_store` 后，重复请求返回已完成的结果。内置存储会记录工具名、参数和调用方的 fingerprint。同一个 key 配上不同请求数据时返回 `fingerprint_mismatch`，应按拒绝或告警处理。空字符串不是显式键，核心会把它当成自动键。

### 审批

`risk_level` 为 `l2` 及以上，或 `require_approval: true`，会要求审批。网关不会睡到 `expires_at` 或 `timeout_ms`。

- 没有审批中心，或明确拒绝：状态 `denied`，错误 `APPROVAL_REJECTED`。不调用 MCP。没有中心时，L2 及以上仍然拒绝。
- 还没决定：状态 `pending_approval`，错误 `APPROVAL_PENDING`。不调用 MCP。`expires_at` 晚于这次调用的超时预算时，结果仍是 pending，调用不会把预算睡完。
- 零配置 SDK 抛 `ApprovalRequiredError`。HTTP 状态是 202。
- 通过审批只打开门。下游服务仍然拥有自己的事务。

## 审计和指标

内置组件：

- `AsyncAuditLogger`
- `InMemoryAuditSink`
- `JsonLinesAuditSink`
- `InMemoryMetrics`
- `Tracer`

`ToolGateway` 接受 `audit` 和 `metrics`。调用结束后记录状态、耗时、错误码和上下文。没有显式 `audit` 时，核心网关写 `logs/tool-audit.jsonl`，可用 `MCP_TOOL_HARNESS_AUDIT_LOG_PATH` 改路径。`ToolPolicy.audit_enabled=false` 跳过该策略的审计写入，不改变指标或工具结果。没有显式 `metrics` 时，核心网关写 `logs/tool-metrics.jsonl`，可用 `MCP_TOOL_HARNESS_METRICS_LOG_PATH` 改路径。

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

线上至少看这些：

- 工具调用 QPS
- 成功率和错误率
- P95 和 P99 延迟
- 限流命中次数
- 熔断打开次数
- 审批拒绝次数
- 下游 MCP 超时次数

## HTTP 服务

`app.py`：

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

启动：

```bash
uvicorn app:app --host 127.0.0.1 --port 8000
```

查看工具：

```bash
curl http://127.0.0.1:8000/tools
```

打开本地控制台：

```text
http://127.0.0.1:8000/console
```

控制台有三个侧边栏页：

- Tool：当前进程注册的工具。
- Chain：从审计 JSONL 聚合出的调用链。
- Metrics：从指标 JSONL 聚合出的次数、状态分布和延迟。

这个控制台没有鉴权。只放在可信网络里，或在前面加上你们自己的访问控制。页面资源在 `mcp_tool_harness/server/console/`，分别是 `index.html`、`console.css` 和 `console.js`。

调用工具：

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

同一个 HTTP 服务提供 `/mcp`。

列出工具：

```bash
curl -X POST http://127.0.0.1:8000/mcp \
  -H 'Content-Type: application/json' \
  -d '{
    "jsonrpc": "2.0",
    "id": "list-001",
    "method": "tools/list"
  }'
```

调用工具：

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

## 框架适配

| 框架 | 模块 |
| --- | --- |
| LangChain | `mcp_tool_harness.adapters.langchain` |
| LlamaIndex | `mcp_tool_harness.adapters.llamaindex` |
| OpenAI Agents SDK | `mcp_tool_harness.adapters.openai_agents` |
| AutoGen | `mcp_tool_harness.adapters.autogen` |
| CrewAI | `mcp_tool_harness.adapters.crewai` |
| Semantic Kernel | `mcp_tool_harness.adapters.semantic_kernel` |

OpenAI Agents SDK：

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

## 用 DeepSeek 试一个工具

准备 gateway：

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

result = agent.run("用工具计算 12 + 30")
print(result.content)
print([item.to_dict() for item in result.tool_invocations])
```

也可以直接跑内置 demo：

```bash
export DEEPSEEK_API_KEY="<your-api-key>"
export DEEPSEEK_BASE_URL="https://api.deepseek.com"
export DEEPSEEK_MODEL="deepseek-chat"

python -m mcp_tool_harness.agent.deepseek "用工具计算 12 + 30" --show-tool-results
```

## 异常和状态

SDK 和轻量 HTTP 的异常：

| 异常 | 何时 |
| --- | --- |
| `ToolNotFoundError` | 工具没注册，或被这个数据面过滤掉 |
| `ToolInputValidationError` | 参数不匹配 `input_schema` |
| `PermissionDeniedError` | 策略拒绝，或生命周期门拒绝 |
| `ApprovalRequiredError` | 工具在等审批。HTTP 状态 202 |
| `RateLimitExceededError` | 配额耗尽 |
| `CircuitOpenError` | 下游连续失败后熔断打开 |
| `IdempotencyConflictError` | 同一个幂等 key 被不同请求数据复用 |
| `ToolTimeoutError` | 工具超时 |
| `ToolExecutionError` | 工具 handler 抛出异常 |

网关归一状态：

| 状态 | 含义 |
| --- | --- |
| `succeeded` | 调用完成 |
| `failed` | handler 或下游调用失败 |
| `denied` | 策略、审批、canary 或生命周期拒绝 |
| `pending_approval` | 审批还没决定。没有调用 MCP |
| `rate_limited` | 配额拒绝 |
| `circuit_open` | 熔断器打开 |

## 生产边界

- 默认的内存 Registry、限流和幂等适合单进程和测试。多实例共享治理需要外部存储或集中服务。
- Harness 不拥有业务事务。写操作工具必须自己保证本地事务、幂等、补偿和对账。
- 审批提供的是门和安全默认。接到企业审批流，并把决定写进审计。
- 指标、审计和 trace 只有基础 sink。接到 Prometheus、OpenTelemetry、ELK 或现有监控。
- 交易、库存、支付、退款工具先压测配额和超时，再开放给 Agent。
- `trade`、`payment`、`risk` 各自跑一个数据面进程。这个包不会替你启动它们。
