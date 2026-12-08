"""Package entry.

``python -m mcp_tool_harness --role data --config <yaml>`` serves the data plane.
Omitting ``--role`` does not start a server. The zero-config SDK stays
``mcp_tool_harness.server.ToolGateway``.
"""

from __future__ import annotations

import argparse
import sys
import threading
from pathlib import Path

from mcp_tool_harness.config import load_yaml_config
from mcp_tool_harness.data_plane import build_data_plane, start_snapshot_poller


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MCP Tool Harness process entry.")
    parser.add_argument("--role", choices=("data",), default=None)
    parser.add_argument("--config", default=None)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)
    if args.role is None:
        parser.error(
            "mcp_tool_harness has no default server. "
            "Pass --role data --config <yaml> for the data plane, "
            "or use mcp_tool_harness.server.ToolGateway for the zero-config SDK."
        )
    if args.role != "data":
        parser.error(f"unsupported role {args.role!r}")
    if not args.config:
        parser.error("--role data requires --config")
    config_path = Path(args.config)
    config = load_yaml_config(config_path.read_text(encoding="utf-8"))
    plane = build_data_plane(config, base_dir=config_path.resolve().parent)
    try:
        import uvicorn
    except ModuleNotFoundError as exc:
        plane.close()
        raise RuntimeError(
            "FastAPI is optional for the mcp_tool_harness data plane. "
            "Install fastapi and uvicorn to use HTTP serving"
            f": {exc}."
        ) from exc
    stop = threading.Event()
    start_snapshot_poller(plane, stop)
    try:
        uvicorn.run(plane.app, host=args.host, port=args.port)
    finally:
        stop.set()
        plane.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
