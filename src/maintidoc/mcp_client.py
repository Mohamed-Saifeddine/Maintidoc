from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

from mcp import Client, StdioServerParameters

from maintidoc.config import Settings
from maintidoc.mcp_server import ACCESS_DENIED


class MCPToolError(RuntimeError):
    pass


class MCPAccessDenied(MCPToolError):
    pass


class MaintenanceMCPClient:
    """Client synchrone autour du protocole MCP stdio officiel."""

    def __init__(self, config: Settings) -> None:
        self.config = config

    def _server_parameters(self) -> StdioServerParameters:
        source_dir = self.config.root_dir / "src"
        environment = {
            "PYTHONPATH": str(source_dir),
            "MAINTENANCE_APPROVAL_SECRET": self.config.approval_secret,
            "MAINTENANCE_DB_PATH": str(self.config.maintenance_db_path),
        }
        for key in ("PATH", "HOME", "TMPDIR"):
            if value := os.environ.get(key):
                environment[key] = value
        return StdioServerParameters(
            command=sys.executable,
            args=["-m", "maintidoc.mcp_server"],
            env=environment,
            cwd=Path(self.config.root_dir),
        )

    async def _call_async(self, tool_name: str, arguments: dict[str, Any]) -> dict:
        async with Client(
            self._server_parameters(),
            read_timeout_seconds=min(float(self.config.agent_timeout), 30.0),
        ) as client:
            result = await client.call_tool(tool_name, arguments)
        if result.is_error:
            message = " ".join(
                getattr(block, "text", "") for block in result.content if hasattr(block, "text")
            ).strip()
            error = MCPAccessDenied if ACCESS_DENIED in message else MCPToolError
            raise error(message or f"Échec de l'outil MCP {tool_name}.")
        if isinstance(result.structured_content, dict):
            return result.structured_content
        for block in result.content:
            text = getattr(block, "text", None)
            if text:
                value = json.loads(text)
                if isinstance(value, dict):
                    return value
        raise MCPToolError(f"L'outil MCP {tool_name} n'a retourné aucun objet structuré.")

    def call(self, tool_name: str, **arguments: Any) -> dict:
        return asyncio.run(self._call_async(tool_name, arguments))

    def get_equipment_history(self, equipment_id: str, access_token: str) -> dict:
        return self.call(
            "get_equipment_history",
            equipment_id=equipment_id,
            access_token=access_token,
        )

    def get_open_tickets(self, equipment_id: str, access_token: str) -> dict:
        return self.call(
            "get_open_tickets",
            equipment_id=equipment_id,
            access_token=access_token,
        )

    def create_ticket(
        self,
        equipment_id: str,
        title: str,
        description: str,
        approval_token: str,
        idempotency_key: str,
        access_token: str,
    ) -> dict:
        return self.call(
            "create_ticket",
            equipment_id=equipment_id,
            title=title,
            description=description,
            approval_token=approval_token,
            idempotency_key=idempotency_key,
            access_token=access_token,
        )
