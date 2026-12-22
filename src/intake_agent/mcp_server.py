"""MCP server (stdio). It can submit and read, but not approve: approval stays with people."""

from typing import Any

from mcp.server import MCPServer

from .agent import Agent, build


def create_mcp(agent: Agent | None = None) -> MCPServer:
    a = agent or build()
    server = MCPServer("intake-agent")

    @server.tool()
    def submit_client_request(text: str) -> dict[str, Any]:
        """Turn a client request into a ticket plus proposed actions awaiting human approval."""
        if not 5 <= len(text) <= 8000:
            raise ValueError("text must have 5 to 8000 characters")
        return a.submit(text)

    @server.tool()
    def list_pending_actions() -> list[dict[str, Any]]:
        """List the actions waiting for a person to approve them."""
        return a.store.rows(
            "SELECT id, tool, args, reason, created FROM actions WHERE status='pending'"
        )

    return server
