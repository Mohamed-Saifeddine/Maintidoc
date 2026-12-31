from __future__ import annotations

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from maintidoc.approval import validate_approval_token
from maintidoc.config import Settings
from maintidoc.maintenance_store import MaintenanceStore
from maintidoc.security import AuthError, User, UserDirectory, user_from_token

ACCESS_DENIED = "Accès refusé"


def create_maintenance_server(config: Settings, store: MaintenanceStore | None = None) -> MCPServer:
    database = store or MaintenanceStore(config.maintenance_db_path, config.maintenance_seed_path)
    directory = UserDirectory(config.users_path)
    server = MCPServer(
        "maintidoc-maintenance",
        instructions=(
            "Serveur fictif de maintenance. Chaque outil vérifie la session signée de "
            "l'utilisateur et son droit sur l'équipement. La création d'un ticket exige en plus "
            "un jeton d'approbation lié à l'utilisateur et au contenu exact."
        ),
    )

    def authorise(access_token: str, equipment_id: str) -> tuple[User, bool]:
        """Contrôle fait à chaque appel ; renvoie aussi si l'équipement est connu."""
        try:
            user = user_from_token(config.approval_secret, directory, access_token)
        except AuthError as exc:
            raise ToolError(f"{ACCESS_DENIED} : {exc}") from exc
        group = database.equipment_group(equipment_id)
        if group and group not in user.groups:
            raise ToolError(f"{ACCESS_DENIED} à l'équipement {equipment_id}.")
        return user, group is not None

    @server.tool()
    def get_equipment_history(equipment_id: str, access_token: str) -> dict:
        """Retourne l'historique fictif d'un équipement autorisé."""
        _user, known = authorise(access_token, equipment_id)
        normalized_id = equipment_id.strip().upper()
        return {
            "equipment_id": normalized_id,
            "known": known,
            "events": database.get_equipment_history(normalized_id) if known else [],
        }

    @server.tool()
    def get_open_tickets(equipment_id: str, access_token: str) -> dict:
        """Retourne les tickets ouverts d'un équipement autorisé."""
        _user, known = authorise(access_token, equipment_id)
        normalized_id = equipment_id.strip().upper()
        return {
            "equipment_id": normalized_id,
            "known": known,
            "tickets": database.get_open_tickets(normalized_id) if known else [],
        }

    @server.tool()
    def create_ticket(
        equipment_id: str,
        title: str,
        description: str,
        approval_token: str,
        idempotency_key: str,
        access_token: str,
    ) -> dict:
        """Crée un ticket après contrôle de l'approbation humaine et de l'idempotence."""
        user, known = authorise(access_token, equipment_id)
        if not known:
            raise ToolError(f"Équipement inconnu : {equipment_id}. Aucun ticket créé.")
        valid, reason = validate_approval_token(
            approval_token,
            config.approval_secret,
            user.username,
            equipment_id,
            title,
            description,
        )
        if not valid:
            raise ToolError(reason)
        return database.create_ticket(
            equipment_id, title, description, user.username, idempotency_key
        )

    return server


if __name__ == "__main__":
    from maintidoc.config import settings

    create_maintenance_server(settings).run(transport="stdio")
