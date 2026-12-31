from __future__ import annotations

from mcp.server import MCPServer

from maintidoc.approval import validate_approval_token
from maintidoc.config import Settings, settings
from maintidoc.maintenance_store import MaintenanceStore


def create_maintenance_server(
    config: Settings = settings,
    store: MaintenanceStore | None = None,
) -> MCPServer:
    database = store or MaintenanceStore(
        config.maintenance_db_path,
        config.maintenance_seed_path,
    )
    server = MCPServer(
        "maintidoc-maintenance",
        instructions=(
            "Serveur fictif de maintenance. Chaque outil vérifie l'utilisateur. "
            "La création d'un ticket exige un jeton d'approbation lié au contenu exact."
        ),
    )

    def require_user(user_id: str) -> None:
        if user_id != config.demo_user_id:
            raise PermissionError("Utilisateur non autorisé pour ce serveur de démonstration.")

    @server.tool()
    def get_equipment_history(equipment_id: str, user_id: str) -> dict:
        """Retourne l'historique fictif d'un équipement autorisé."""
        require_user(user_id)
        normalized_id = equipment_id.strip().upper()
        return {
            "equipment_id": normalized_id,
            "known": database.equipment_exists(normalized_id),
            "events": database.get_equipment_history(normalized_id),
        }

    @server.tool()
    def get_open_tickets(equipment_id: str, user_id: str) -> dict:
        """Retourne les tickets ouverts d'un équipement autorisé."""
        require_user(user_id)
        normalized_id = equipment_id.strip().upper()
        return {
            "equipment_id": normalized_id,
            "known": database.equipment_exists(normalized_id),
            "tickets": database.get_open_tickets(normalized_id),
        }

    @server.tool()
    def create_ticket(
        equipment_id: str,
        title: str,
        description: str,
        approval_token: str,
        idempotency_key: str,
        user_id: str,
    ) -> dict:
        """Crée un ticket après contrôle de l'approbation humaine et de l'idempotence."""
        require_user(user_id)
        if not database.equipment_exists(equipment_id):
            raise ValueError(f"Équipement inconnu : {equipment_id}. Aucun ticket créé.")
        valid, reason = validate_approval_token(
            approval_token,
            config.approval_secret,
            user_id,
            equipment_id,
            title,
            description,
        )
        if not valid:
            raise PermissionError(reason)
        return database.create_ticket(
            equipment_id,
            title,
            description,
            user_id,
            idempotency_key,
        )

    return server


mcp = create_maintenance_server()


if __name__ == "__main__":
    mcp.run(transport="stdio")
