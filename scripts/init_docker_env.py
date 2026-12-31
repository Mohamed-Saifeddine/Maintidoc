"""Crée .env.docker avec des secrets aléatoires. N'écrase jamais un fichier existant."""

from __future__ import annotations

import os
import secrets
from pathlib import Path

TARGET = Path(__file__).resolve().parents[1] / ".env.docker"
NAMES = ["POSTGRES_PASSWORD", "MINIO_PASSWORD", "MAINTENANCE_APPROVAL_SECRET"]


def main() -> None:
    try:
        descriptor = os.open(TARGET, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        print(f"{TARGET.name} existe déjà : conservé.")
        return
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
        stream.writelines(f"{name}={secrets.token_hex(24)}\n" for name in NAMES)
    print(f"{TARGET.name} créé, hors de Git.")


if __name__ == "__main__":
    main()
