import asyncio
import json

from mcp import Client

from maintidoc.approval import issue_approval_token, ticket_idempotency_key
from maintidoc.maintenance_store import MaintenanceStore
from maintidoc.mcp_server import create_maintenance_server
from maintidoc.security import issue_session_token

TEXT = ("Contrôle température", "Contrôler le moteur avant intervention.")


def call(config, *requests):
    server = create_maintenance_server(config)

    async def scenario():
        async with Client(server) as client:
            return [await client.call_tool(name, arguments) for name, arguments in requests]

    return asyncio.run(scenario())


def session(username: str) -> str:
    return issue_session_token("secret-de-test", username, 5)


def ticket(equipment="PUMP-A-001", approver="tech.pompes", caller="tech.pompes", **changes) -> dict:
    content = (approver, equipment, *TEXT)
    return {
        "equipment_id": equipment,
        "title": TEXT[0],
        "description": TEXT[1],
        "approval_token": issue_approval_token("secret-de-test", *content),
        "idempotency_key": ticket_idempotency_key(*content),
        "access_token": session(caller),
        **changes,
    }


def test_ticket_requires_exact_approval_and_is_idempotent(config) -> None:
    first, second, modified, unapproved = call(
        config,
        ("create_ticket", ticket()),
        ("create_ticket", ticket()),
        ("create_ticket", ticket(title="Contenu modifié")),
        ("create_ticket", ticket(approval_token="faux.jeton")),
    )
    created, duplicate = (json.loads(result.content[0].text) for result in (first, second))
    assert created["ticket_id"] == duplicate["ticket_id"]
    assert duplicate["duplicate_prevented"] and not created["duplicate_prevented"]
    assert modified.is_error and unapproved.is_error


def test_every_tool_checks_identity_and_equipment(config) -> None:
    pump = {"equipment_id": "PUMP-A-001"}
    results = call(
        config,
        ("get_equipment_history", {**pump, "access_token": session("tech.convoyeurs")}),
        ("get_open_tickets", {**pump, "access_token": session("tech.convoyeurs")}),
        ("get_equipment_history", {**pump, "access_token": session("intrus")}),
        ("get_equipment_history", {**pump, "access_token": "faux"}),
        ("create_ticket", ticket(caller="tech.convoyeurs")),
        # Un autre utilisateur autorisé ne peut pas utiliser l'approbation du technicien.
        ("create_ticket", ticket(caller="responsable")),
    )
    assert all(result.is_error for result in results)
    assert "Accès refusé" in results[0].content[0].text


def test_unknown_equipment_is_refused_by_server(config) -> None:
    refused, unknown, known = call(
        config,
        ("create_ticket", ticket(equipment="ZZZ-999")),
        (
            "get_equipment_history",
            {"equipment_id": "ZZZ-999", "access_token": session("tech.pompes")},
        ),
        (
            "get_equipment_history",
            {"equipment_id": "pump-a-001", "access_token": session("tech.pompes")},
        ),
    )
    assert refused.is_error
    assert json.loads(unknown.content[0].text)["known"] is False
    assert len(json.loads(known.content[0].text)["events"]) == 1


def test_seed_is_loaded_once(config) -> None:
    for _ in range(2):
        store = MaintenanceStore(config.maintenance_db_path, config.maintenance_seed_path)
    assert len(store.get_equipment_history("PUMP-A-001")) == 1
