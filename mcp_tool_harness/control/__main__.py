"""Run the control plane: ``python -m mcp_tool_harness.control --config <yaml>``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from mcp_tool_harness.config import load_yaml_config
from mcp_tool_harness.control.app import create_control_app


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Serve the MCP Tool Harness control plane.")
    parser.add_argument("--config", required=True, help="YAML file with tool_harness.state.sqlite_path")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    args = parser.parse_args(argv)
    config_path = Path(args.config)
    config = load_yaml_config(config_path.read_text(encoding="utf-8"))
    app = create_control_app(config, base_dir=str(config_path.resolve().parent))
    try:
        import uvicorn
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "FastAPI is optional for mcp_tool_harness.control. "
            "Install fastapi and uvicorn to use HTTP serving"
            f": {exc}."
        ) from exc
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
