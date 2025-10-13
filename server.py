import os
from pathlib import Path

# Try both import paths to maximize compatibility with different FastMCP installs
try:
    from fastmcp import FastMCP  # type: ignore
except Exception:  # pragma: no cover - fallback import path
    from mcp.server.fastmcp import FastMCP  # type: ignore


def _register_tools(mcp: "FastMCP") -> None:
    # Local imports so tools can reference project paths reliably
    from tools.wireless import register as register_wireless

    register_wireless(mcp)
    # docs_search removed per new design; tools should be self-contained


def create_app() -> "FastMCP":
    """Create and configure the FastMCP app.

    The server exposes a suite of wireless simulation tools. Tools prefer
    Sionna/TensorFlow if available and fallback to NumPy for portability.
    """
    app = FastMCP("wireless-sionna-tools")
    _register_tools(app)
    return app


if __name__ == "__main__":
    app = create_app()
    # Run as a stdio MCP server (default for FastMCP). Cursor will spawn this
    # process per .cursor/mcp.json configuration.
    app.run()


