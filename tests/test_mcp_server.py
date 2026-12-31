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
    store.register_equipment("PUMP-A-001")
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


def test_mcp_server_refuses_ticket_for_unknown_equipment(tmp_path) -> None:
    seed = tmp_path / "seed.json"
    seed.write_text(json.dumps({"equipment": ["PUMP-A-001"]}), encoding="utf-8")
    config = Settings(
        maintenance_db_path=tmp_path / "maintenance.db",
        maintenance_seed_path=seed,
        approval_secret="test-secret",
        demo_user_id="user-test",
    )
    store = MaintenanceStore(config.maintenance_db_path, seed)
    server = create_maintenance_server(config, store)
    content = ("ZZZ-999", "Contrôle", "Contrôler avant intervention.")

    async def scenario():
        async with Client(server) as client:
            ticket = await client.call_tool(
                "create_ticket",
                {
                    "equipment_id": content[0],
                    "title": content[1],
                    "description": content[2],
                    "approval_token": issue_approval_token("test-secret", "user-test", *content),
                    "idempotency_key": ticket_idempotency_key("user-test", *content),
                    "user_id": "user-test",
                },
            )
            unknown, known = [
                await client.call_tool(
                    "get_equipment_history", {"equipment_id": name, "user_id": "user-test"}
                )
                for name in ("ZZZ-999", "pump-a-001")
            ]
        return ticket.is_error, *(json.loads(r.content[0].text) for r in (unknown, known))

    refused, unknown, known = asyncio.run(scenario())
    assert refused
    assert store.get_open_tickets("ZZZ-999") == []
    assert unknown["known"] is False
    assert known["known"] is True
