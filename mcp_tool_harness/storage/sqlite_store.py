"""Optional SQLite repositories for catalog, policy, and approval state.

The database is one file. Identity lookup is an index only. Schema conflicts
for ``server_id + name + version`` stay in ``Registry`` and are not enforced
by a second SQL rule.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import threading
from pathlib import Path
from typing import Any

from mcp_tool_harness.core.models import ApprovalStatus, ApprovalTask, ToolPolicy, ToolServer, ToolSpec
from mcp_tool_harness.ports.catalog import (
    ApprovalRepository,
    PolicyRepository,
    ToolRepository,
    ToolServerRepository,
)
from mcp_tool_harness.storage.model_codec import (
    approval_task_from_json,
    tool_policy_from_json,
    tool_server_from_json,
    tool_spec_from_json,
)


class PolicySnapshotMissing(LookupError):
    """Raised when policy rollback has no previous snapshot to restore."""


class SqliteGovernanceStore:
    """One SQLite connection shared by the governance repositories."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._closed = False
        self._init_schema()

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._conn.close()
            self._closed = True

    def save_server(self, server: ToolServer) -> ToolServer:
        payload = server.to_json()
        with self._lock:
            self._require_open()
            try:
                existing = self._conn.execute(
                    "SELECT 1 FROM tool_servers WHERE server_id = ?",
                    (server.server_id,),
                ).fetchone()
                if existing is None:
                    self._conn.execute(
                        """
                        INSERT INTO tool_servers (server_id, payload, seq)
                        VALUES (?, ?, ?)
                        """,
                        (server.server_id, payload, self._next_seq("tool_servers")),
                    )
                else:
                    self._conn.execute(
                        "UPDATE tool_servers SET payload = ? WHERE server_id = ?",
                        (payload, server.server_id),
                    )
                self._bump_revision_locked()
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
        return tool_server_from_json(payload)

    def get_server(self, server_id: str) -> ToolServer | None:
        with self._lock:
            self._require_open()
            row = self._conn.execute(
                "SELECT payload FROM tool_servers WHERE server_id = ?",
                (server_id,),
            ).fetchone()
        if row is None:
            return None
        return tool_server_from_json(row["payload"])

    def list_servers(self) -> list[ToolServer]:
        with self._lock:
            self._require_open()
            rows = self._conn.execute(
                "SELECT payload FROM tool_servers ORDER BY seq"
            ).fetchall()
        return [tool_server_from_json(row["payload"]) for row in rows]

    def delete_server(self, server_id: str) -> bool:
        with self._lock:
            self._require_open()
            try:
                cursor = self._conn.execute(
                    "DELETE FROM tool_servers WHERE server_id = ?",
                    (server_id,),
                )
                if cursor.rowcount > 0:
                    self._bump_revision_locked()
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
        return cursor.rowcount > 0

    def save_tool(self, tool: ToolSpec) -> ToolSpec:
        payload = tool.to_json()
        with self._lock:
            self._require_open()
            try:
                previous = self._conn.execute(
                    "SELECT payload FROM tools WHERE tool_id = ?",
                    (tool.tool_id,),
                ).fetchone()
                if previous is not None:
                    old = tool_spec_from_json(previous["payload"])
                    self._conn.execute(
                        """
                        DELETE FROM tool_identity
                        WHERE server_id = ? AND name = ? AND version = ?
                        """,
                        old.identity,
                    )
                    self._conn.execute(
                        """
                        UPDATE tools
                        SET server_id = ?, name = ?, version = ?, enabled = ?, payload = ?
                        WHERE tool_id = ?
                        """,
                        (
                            tool.server_id,
                            tool.name,
                            tool.version,
                            int(bool(tool.enabled)),
                            payload,
                            tool.tool_id,
                        ),
                    )
                else:
                    self._conn.execute(
                        """
                        INSERT INTO tools (tool_id, server_id, name, version, enabled, payload, seq)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            tool.tool_id,
                            tool.server_id,
                            tool.name,
                            tool.version,
                            int(bool(tool.enabled)),
                            payload,
                            self._next_seq("tools"),
                        ),
                    )
                self._conn.execute(
                    """
                    INSERT INTO tool_identity (server_id, name, version, tool_id)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(server_id, name, version) DO UPDATE SET tool_id = excluded.tool_id
                    """,
                    (*tool.identity, tool.tool_id),
                )
                self._bump_revision_locked()
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
        return tool_spec_from_json(payload)

    def get_tool(self, tool_id: str) -> ToolSpec | None:
        with self._lock:
            self._require_open()
            row = self._conn.execute(
                "SELECT payload FROM tools WHERE tool_id = ?",
                (tool_id,),
            ).fetchone()
        if row is None:
            return None
        return tool_spec_from_json(row["payload"])

    def get_tool_by_identity(self, server_id: str, name: str, version: str) -> ToolSpec | None:
        with self._lock:
            self._require_open()
            row = self._conn.execute(
                """
                SELECT tools.payload
                FROM tool_identity
                JOIN tools ON tools.tool_id = tool_identity.tool_id
                WHERE tool_identity.server_id = ? AND tool_identity.name = ? AND tool_identity.version = ?
                """,
                (server_id, name, version),
            ).fetchone()
        if row is None:
            return None
        return tool_spec_from_json(row["payload"])

    def list_tools(self, server_id: str | None, enabled: bool | None) -> list[ToolSpec]:
        with self._lock:
            self._require_open()
            rows = self._conn.execute("SELECT payload FROM tools ORDER BY seq").fetchall()
        tools = [tool_spec_from_json(row["payload"]) for row in rows]
        if server_id is not None:
            tools = [item for item in tools if item.server_id == server_id]
        if enabled is not None:
            tools = [item for item in tools if item.enabled is enabled]
        return tools

    def delete_tool(self, tool_id: str) -> bool:
        with self._lock:
            self._require_open()
            try:
                row = self._conn.execute(
                    "SELECT payload FROM tools WHERE tool_id = ?",
                    (tool_id,),
                ).fetchone()
                if row is None:
                    return False
                tool = tool_spec_from_json(row["payload"])
                self._conn.execute("DELETE FROM tools WHERE tool_id = ?", (tool_id,))
                self._conn.execute(
                    """
                    DELETE FROM tool_identity
                    WHERE server_id = ? AND name = ? AND version = ?
                    """,
                    tool.identity,
                )
                self._bump_revision_locked()
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
        return True

    def save_policy(self, policy: ToolPolicy) -> ToolPolicy:
        payload = policy.to_json()
        with self._lock:
            self._require_open()
            try:
                self._upsert_policy_locked(policy, payload)
                self._bump_revision_locked()
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
        return tool_policy_from_json(payload)

    def get_policy(self, policy_id: str) -> ToolPolicy | None:
        with self._lock:
            self._require_open()
            row = self._conn.execute(
                "SELECT payload FROM policies WHERE policy_id = ?",
                (policy_id,),
            ).fetchone()
        if row is None:
            return None
        return tool_policy_from_json(row["payload"])

    def list_policies(
        self,
        server_id: str | None,
        tool_name: str | None,
        enabled: bool | None,
    ) -> list[ToolPolicy]:
        with self._lock:
            self._require_open()
            rows = self._conn.execute("SELECT payload FROM policies ORDER BY seq").fetchall()
        policies = [tool_policy_from_json(row["payload"]) for row in rows]
        if server_id is not None:
            policies = [
                item
                for item in policies
                if item.server_id is None or item.server_id == server_id
            ]
        if tool_name is not None:
            policies = [
                item
                for item in policies
                if item.tool_name == "*" or item.tool_name == tool_name
            ]
        if enabled is not None:
            policies = [item for item in policies if item.enabled is enabled]
        return policies

    def delete_policy(self, policy_id: str) -> bool:
        with self._lock:
            self._require_open()
            try:
                cursor = self._conn.execute(
                    "DELETE FROM policies WHERE policy_id = ?",
                    (policy_id,),
                )
                if cursor.rowcount > 0:
                    self._bump_revision_locked()
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
        return cursor.rowcount > 0

    def save_approval(self, task: ApprovalTask) -> ApprovalTask:
        payload = task.to_json()
        with self._lock:
            self._require_open()
            try:
                existing = self._conn.execute(
                    "SELECT 1 FROM approvals WHERE approval_id = ?",
                    (task.approval_id,),
                ).fetchone()
                if existing is None:
                    self._conn.execute(
                        """
                        INSERT INTO approvals (approval_id, status, requested_by, payload, seq)
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        (
                            task.approval_id,
                            task.status.value,
                            task.requested_by,
                            payload,
                            self._next_seq("approvals"),
                        ),
                    )
                else:
                    self._conn.execute(
                        """
                        UPDATE approvals
                        SET status = ?, requested_by = ?, payload = ?
                        WHERE approval_id = ?
                        """,
                        (task.status.value, task.requested_by, payload, task.approval_id),
                    )
                self._bump_revision_locked()
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
        return approval_task_from_json(payload)

    def get_approval(self, approval_id: str) -> ApprovalTask | None:
        with self._lock:
            self._require_open()
            row = self._conn.execute(
                "SELECT payload FROM approvals WHERE approval_id = ?",
                (approval_id,),
            ).fetchone()
        if row is None:
            return None
        return approval_task_from_json(row["payload"])

    def list_approvals(
        self,
        status: ApprovalStatus | None,
        requested_by: str | None,
        limit: int,
    ) -> list[ApprovalTask]:
        if limit <= 0:
            raise ValueError("limit must be positive")
        with self._lock:
            self._require_open()
            rows = self._conn.execute("SELECT payload FROM approvals ORDER BY seq").fetchall()
        tasks = [approval_task_from_json(row["payload"]) for row in rows]
        if status is not None:
            tasks = [item for item in tasks if item.status == status]
        if requested_by is not None:
            tasks = [item for item in tasks if item.requested_by == requested_by]
        return tasks[-limit:]

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS tool_servers (
                server_id TEXT PRIMARY KEY,
                payload TEXT NOT NULL,
                seq INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS tools (
                tool_id TEXT PRIMARY KEY,
                server_id TEXT NOT NULL,
                name TEXT NOT NULL,
                version TEXT NOT NULL,
                enabled INTEGER NOT NULL,
                payload TEXT NOT NULL,
                seq INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS tool_identity (
                server_id TEXT NOT NULL,
                name TEXT NOT NULL,
                version TEXT NOT NULL,
                tool_id TEXT NOT NULL,
                PRIMARY KEY (server_id, name, version)
            );
            CREATE TABLE IF NOT EXISTS policies (
                policy_id TEXT PRIMARY KEY,
                server_id TEXT,
                tool_name TEXT NOT NULL,
                enabled INTEGER NOT NULL,
                payload TEXT NOT NULL,
                seq INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS approvals (
                approval_id TEXT PRIMARY KEY,
                status TEXT NOT NULL,
                requested_by TEXT,
                payload TEXT NOT NULL,
                seq INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS catalog_revision (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                revision INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS policy_snapshot (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                payload TEXT NOT NULL
            );
            INSERT OR IGNORE INTO catalog_revision (id, revision) VALUES (1, 0);
            """
        )
        self._conn.commit()

    def _next_seq(self, table: str) -> int:
        row = self._conn.execute(f"SELECT COALESCE(MAX(seq), 0) + 1 AS seq FROM {table}").fetchone()
        return int(row["seq"])

    def read_revision(self) -> int:
        """Return the catalog revision without loading rows.

        The read transaction is closed before returning so a later read sees
        commits from the control-plane connection.
        """

        with self._lock:
            self._require_open()
            try:
                return self._revision_locked()
            finally:
                self._conn.rollback()

    def read_catalog(self) -> dict[str, Any]:
        """Load servers, tools, policies, approvals, and the current revision."""

        with self._lock:
            self._require_open()
            try:
                servers = [
                    tool_server_from_json(row["payload"])
                    for row in self._conn.execute(
                        "SELECT payload FROM tool_servers ORDER BY seq"
                    ).fetchall()
                ]
                tools = [
                    tool_spec_from_json(row["payload"])
                    for row in self._conn.execute(
                        "SELECT payload FROM tools ORDER BY seq"
                    ).fetchall()
                ]
                policies = [
                    tool_policy_from_json(row["payload"])
                    for row in self._conn.execute(
                        "SELECT payload FROM policies ORDER BY seq"
                    ).fetchall()
                ]
                approvals = [
                    approval_task_from_json(row["payload"])
                    for row in self._conn.execute(
                        "SELECT payload FROM approvals ORDER BY seq"
                    ).fetchall()
                ]
                return {
                    "revision": self._revision_locked(),
                    "servers": servers,
                    "tools": tools,
                    "policies": policies,
                    "approvals": approvals,
                }
            finally:
                self._conn.rollback()

    def publish_policy(self, policy: ToolPolicy) -> tuple[ToolPolicy, int]:
        """Store the current policy rows, then upsert one policy and bump revision."""

        payload = policy.to_json()
        with self._lock:
            self._require_open()
            try:
                self._write_policy_snapshot_locked(self._policy_payloads_locked())
                self._upsert_policy_locked(policy, payload)
                revision = self._bump_revision_locked()
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
        return tool_policy_from_json(payload), revision

    def rollback_policies(self) -> tuple[list[ToolPolicy], int]:
        """Restore the previous policy snapshot and bump revision once."""

        with self._lock:
            self._require_open()
            try:
                row = self._conn.execute(
                    "SELECT payload FROM policy_snapshot WHERE id = 1"
                ).fetchone()
                if row is None:
                    raise PolicySnapshotMissing("no previous policy snapshot")
                previous_payloads = json.loads(row["payload"])
                if not isinstance(previous_payloads, list):
                    raise PolicySnapshotMissing("policy snapshot payload is not a list")
                current_payloads = self._policy_payloads_locked()
                self._conn.execute("DELETE FROM policies")
                restored: list[ToolPolicy] = []
                for item in previous_payloads:
                    if not isinstance(item, str):
                        raise PolicySnapshotMissing("policy snapshot entry is not text")
                    restored_policy = tool_policy_from_json(item)
                    self._upsert_policy_locked(restored_policy, item)
                    restored.append(restored_policy)
                self._write_policy_snapshot_locked(current_payloads)
                revision = self._bump_revision_locked()
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
        return restored, revision

    def _revision_locked(self) -> int:
        row = self._conn.execute(
            "SELECT revision FROM catalog_revision WHERE id = 1"
        ).fetchone()
        if row is None:
            return 0
        return int(row["revision"])

    def _bump_revision_locked(self) -> int:
        revision = self._revision_locked() + 1
        self._conn.execute(
            """
            INSERT INTO catalog_revision (id, revision) VALUES (1, ?)
            ON CONFLICT(id) DO UPDATE SET revision = excluded.revision
            """,
            (revision,),
        )
        return revision

    def _policy_payloads_locked(self) -> list[str]:
        rows = self._conn.execute("SELECT payload FROM policies ORDER BY seq").fetchall()
        return [str(row["payload"]) for row in rows]

    def _write_policy_snapshot_locked(self, payloads: list[str]) -> None:
        self._conn.execute(
            """
            INSERT INTO policy_snapshot (id, payload) VALUES (1, ?)
            ON CONFLICT(id) DO UPDATE SET payload = excluded.payload
            """,
            (json.dumps(payloads),),
        )

    def _upsert_policy_locked(self, policy: ToolPolicy, payload: str) -> None:
        existing = self._conn.execute(
            "SELECT 1 FROM policies WHERE policy_id = ?",
            (policy.policy_id,),
        ).fetchone()
        if existing is None:
            self._conn.execute(
                """
                INSERT INTO policies (policy_id, server_id, tool_name, enabled, payload, seq)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    policy.policy_id,
                    policy.server_id,
                    policy.tool_name,
                    int(bool(policy.enabled)),
                    payload,
                    self._next_seq("policies"),
                ),
            )
            return
        self._conn.execute(
            """
            UPDATE policies
            SET server_id = ?, tool_name = ?, enabled = ?, payload = ?
            WHERE policy_id = ?
            """,
            (
                policy.server_id,
                policy.tool_name,
                int(bool(policy.enabled)),
                payload,
                policy.policy_id,
            ),
        )

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("SQLite governance store is closed")


def _coerce_store(store: SqliteGovernanceStore | str | Path) -> SqliteGovernanceStore:
    if isinstance(store, SqliteGovernanceStore):
        return store
    return SqliteGovernanceStore(store)


class SqliteToolServerRepository(ToolServerRepository):
    def __init__(self, store: SqliteGovernanceStore | str | Path) -> None:
        self._store = _coerce_store(store)

    async def save(self, server: ToolServer) -> ToolServer:
        return await asyncio.to_thread(self._store.save_server, server)

    async def get(self, server_id: str) -> ToolServer | None:
        return await asyncio.to_thread(self._store.get_server, server_id)

    async def list_servers(self) -> list[ToolServer]:
        return await asyncio.to_thread(self._store.list_servers)

    async def delete(self, server_id: str) -> bool:
        return await asyncio.to_thread(self._store.delete_server, server_id)


class SqliteToolRepository(ToolRepository):
    def __init__(self, store: SqliteGovernanceStore | str | Path) -> None:
        self._store = _coerce_store(store)

    async def save(self, tool: ToolSpec) -> ToolSpec:
        return await asyncio.to_thread(self._store.save_tool, tool)

    async def get(self, tool_id: str) -> ToolSpec | None:
        return await asyncio.to_thread(self._store.get_tool, tool_id)

    async def get_by_identity(
        self,
        server_id: str,
        name: str,
        version: str = "1.0.0",
    ) -> ToolSpec | None:
        return await asyncio.to_thread(self._store.get_tool_by_identity, server_id, name, version)

    async def list_tools(
        self,
        server_id: str | None = None,
        enabled: bool | None = None,
    ) -> list[ToolSpec]:
        return await asyncio.to_thread(self._store.list_tools, server_id, enabled)

    async def delete(self, tool_id: str) -> bool:
        return await asyncio.to_thread(self._store.delete_tool, tool_id)


class SqlitePolicyRepository(PolicyRepository):
    def __init__(self, store: SqliteGovernanceStore | str | Path) -> None:
        self._store = _coerce_store(store)

    async def save(self, policy: ToolPolicy) -> ToolPolicy:
        return await asyncio.to_thread(self._store.save_policy, policy)

    async def get(self, policy_id: str) -> ToolPolicy | None:
        return await asyncio.to_thread(self._store.get_policy, policy_id)

    async def list_policies(
        self,
        server_id: str | None = None,
        tool_name: str | None = None,
        enabled: bool | None = None,
    ) -> list[ToolPolicy]:
        return await asyncio.to_thread(self._store.list_policies, server_id, tool_name, enabled)

    async def delete(self, policy_id: str) -> bool:
        return await asyncio.to_thread(self._store.delete_policy, policy_id)


class SqliteApprovalRepository(ApprovalRepository):
    def __init__(self, store: SqliteGovernanceStore | str | Path) -> None:
        self._store = _coerce_store(store)

    async def save(self, task: ApprovalTask) -> ApprovalTask:
        return await asyncio.to_thread(self._store.save_approval, task)

    async def get(self, approval_id: str) -> ApprovalTask | None:
        return await asyncio.to_thread(self._store.get_approval, approval_id)

    async def list_tasks(
        self,
        status: ApprovalStatus | None = None,
        requested_by: str | None = None,
        limit: int = 100,
    ) -> list[ApprovalTask]:
        return await asyncio.to_thread(self._store.list_approvals, status, requested_by, limit)
