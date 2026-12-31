from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4


class MaintenanceStore:
    """Stockage SQLite fictif utilisé par le serveur MCP de démonstration."""

    def __init__(self, database_path: Path, seed_path: Path | None = None) -> None:
        self.database_path = database_path
        self.seed_path = seed_path
        database_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.executescript(
                """
                DROP TABLE IF EXISTS equipment;
                CREATE TABLE IF NOT EXISTS equipment_registry (
                    equipment_id TEXT PRIMARY KEY,
                    access_group TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    equipment_id TEXT NOT NULL,
                    occurred_at TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    technician TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS tickets (
                    ticket_id TEXT PRIMARY KEY,
                    equipment_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    description TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    created_by TEXT NOT NULL,
                    idempotency_key TEXT NOT NULL UNIQUE
                );
                """
            )
            if self.seed_path and self.seed_path.exists():
                data = json.loads(self.seed_path.read_text(encoding="utf-8"))
                # À chaque démarrage : une base créée avant ce registre est ainsi complétée.
                self._register(connection, data.get("equipment", []))
                self._seed(connection, data)

    @staticmethod
    def _register(connection: sqlite3.Connection, equipment: list[dict]) -> None:
        connection.executemany(
            "INSERT OR REPLACE INTO equipment_registry VALUES (:equipment_id, :group)", equipment
        )

    def equipment_group(self, equipment_id: str) -> str | None:
        """Groupe autorisé pour un équipement, ou None s'il est inconnu."""
        with self._connect() as connection:
            row = connection.execute(
                "SELECT access_group FROM equipment_registry WHERE equipment_id = ?",
                (equipment_id.strip().upper(),),
            ).fetchone()
        return row["access_group"] if row else None

    def _seed(self, connection: sqlite3.Connection, data: dict) -> None:
        connection.executemany(
            """
            INSERT INTO history (equipment_id, occurred_at, summary, technician)
            SELECT :equipment_id, :occurred_at, :summary, :technician
            WHERE NOT EXISTS (
                SELECT 1 FROM history
                WHERE equipment_id = :equipment_id AND occurred_at = :occurred_at
            )
            """,
            data.get("history", []),
        )
        connection.executemany(
            """
            INSERT OR IGNORE INTO tickets
            (ticket_id, equipment_id, title, description, status, created_at, created_by,
             idempotency_key)
            VALUES (:ticket_id, :equipment_id, :title, :description, :status, :created_at,
                    :created_by, :idempotency_key)
            """,
            data.get("tickets", []),
        )

    def get_equipment_history(self, equipment_id: str) -> list[dict]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT equipment_id, occurred_at, summary, technician
                FROM history WHERE equipment_id = ? ORDER BY occurred_at DESC
                """,
                (equipment_id.upper(),),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_open_tickets(self, equipment_id: str) -> list[dict]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT ticket_id, equipment_id, title, description, status, created_at, created_by
                FROM tickets WHERE equipment_id = ? AND status = 'open' ORDER BY created_at DESC
                """,
                (equipment_id.upper(),),
            ).fetchall()
        return [dict(row) for row in rows]

    def create_ticket(
        self,
        equipment_id: str,
        title: str,
        description: str,
        created_by: str,
        idempotency_key: str,
    ) -> dict:
        with self._connect() as connection:
            existing = connection.execute(
                """
                SELECT ticket_id, equipment_id, title, description, status, created_at, created_by
                FROM tickets WHERE idempotency_key = ?
                """,
                (idempotency_key,),
            ).fetchone()
            if existing:
                return {**dict(existing), "duplicate_prevented": True}

            ticket = {
                "ticket_id": f"TKT-{uuid4().hex[:8].upper()}",
                "equipment_id": equipment_id.upper(),
                "title": title.strip(),
                "description": description.strip(),
                "status": "open",
                "created_at": datetime.now(UTC).isoformat(),
                "created_by": created_by,
                "idempotency_key": idempotency_key,
            }
            connection.execute(
                """
                INSERT INTO tickets
                (ticket_id, equipment_id, title, description, status, created_at, created_by,
                 idempotency_key)
                VALUES (:ticket_id, :equipment_id, :title, :description, :status, :created_at,
                        :created_by, :idempotency_key)
                """,
                ticket,
            )
        return {key: value for key, value in ticket.items() if key != "idempotency_key"} | {
            "duplicate_prevented": False
        }
