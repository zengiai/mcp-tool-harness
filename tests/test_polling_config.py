from __future__ import annotations

from pathlib import Path

import pytest

from mcp_tool_harness.config import PollingYamlConfigSource, YamlConfigSource
from mcp_tool_harness.core import Registry


YAML = """
tool_harness:
  policies:
    - tool_name: coupon.reserve
      risk_level: l1
      allowed_agents: [coupon-agent]
"""


@pytest.mark.asyncio
async def test_polling_yaml_source_applies_only_when_mtime_or_hash_changes(tmp_path: Path) -> None:
    path = tmp_path / "policy.yaml"
    path.write_text(YAML, encoding="utf-8")
    source = YamlConfigSource(path)
    polling = PollingYamlConfigSource(source)
    registry = Registry(cache_ttl_seconds=0)

    loaded = await polling.load()
    direct = await source.load()
    assert loaded.policies[0].tool_name == direct.policies[0].tool_name == "coupon.reserve"
    assert loaded.policies[0].risk_level.value == "l1"

    assert await polling.poll_once(registry) is True
    stored = await registry.list_policies(tool_name="coupon.reserve")
    assert len(stored) == 1
    updated_at = stored[0].updated_at

    assert await polling.poll_once(registry) is False
    again = await registry.list_policies(tool_name="coupon.reserve")
    assert again[0].updated_at == updated_at
    assert again[0].risk_level.value == "l1"

    path.write_text(YAML.replace("risk_level: l1", "risk_level: l2"), encoding="utf-8")
    assert await polling.poll_once(registry) is True
    changed = await registry.list_policies(tool_name="coupon.reserve")
    assert changed[0].risk_level.value == "l2"
    assert changed[0].updated_at != updated_at
