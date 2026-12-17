import asyncio
import json

from mcp import Client

from maintidoc.approval import issue_approval_token, ticket_idempotency_key
from maintidoc.config import Settings
from maintidoc.maintenance_store import MaintenanceStore
from maintidoc.mcp_server import create_maintenance_server


def test_mcp_create_ticket_requires_approval_and_is_idempotent(tmp_path) -> None:
    config = Settings(
        maintenance_db_path=tmp_path / "maintenance.db",
        maintenance_seed_path=tmp_path / "missing.json",
        approval_secret="test-secret",
        demo_user_id="user-test",
    )
    store = MaintenanceStore(config.maintenance_db_path)
    server = create_maintenance_server(config, store)
    token = issue_approval_token(
        config.approval_secret,
        config.demo_user_id,
        "PUMP-A-001",
        "Contrôle température",
        "Contrôler le moteur avant intervention.",
    )
    key = ticket_idempotency_key(
        config.demo_user_id,
        "PUMP-A-001",
        "Contrôle température",
        "Contrôler le moteur avant intervention.",
    )
    arguments = {
        "equipment_id": "PUMP-A-001",
        "title": "Contrôle température",
        "description": "Contrôler le moteur avant intervention.",
        "approval_token": token,
        "idempotency_key": key,
        "user_id": config.demo_user_id,
    }

    async def scenario() -> tuple[dict, dict, bool, bool]:
        async with Client(server) as client:
            first = await client.call_tool("create_ticket", arguments)
            second = await client.call_tool("create_ticket", arguments)
            denied = await client.call_tool(
                "create_ticket", {**arguments, "title": "Contenu modifié"}
            )
            unauthorized = await client.call_tool(
                "get_equipment_history",
                {"equipment_id": "PUMP-A-001", "user_id": "intruder"},
            )
        first_data = first.structured_content or json.loads(first.content[0].text)
        second_data = second.structured_content or json.loads(second.content[0].text)
        return first_data, second_data, denied.is_error, unauthorized.is_error

    first, second, denied, unauthorized = asyncio.run(scenario())
    assert first["ticket_id"] == second["ticket_id"]
    assert not first["duplicate_prevented"]
    assert second["duplicate_prevented"]
    assert denied
    assert unauthorized
