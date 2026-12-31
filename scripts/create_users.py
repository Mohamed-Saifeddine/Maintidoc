"""Crée data/users.json : comptes fictifs de démonstration, mots de passe hachés (scrypt)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from maintidoc.security import hash_password

# Identifiants publics d'une démonstration locale : à remplacer pour tout autre usage.
DEMO_ACCOUNTS = [
    ("tech.pompes", "Technicien pompes (fictif)", "technicien", ["equipe-pompes"], "demo-pompes"),
    (
        "tech.convoyeurs",
        "Technicien convoyeurs (fictif)",
        "technicien",
        ["equipe-convoyeurs"],
        "demo-convoyeurs",
    ),
    (
        "responsable",
        "Responsable maintenance (fictif)",
        "responsable",
        ["equipe-pompes", "equipe-convoyeurs", "responsables"],
        "demo-responsable",
    ),
]


def main() -> None:
    users = [
        {
            "username": username,
            "display_name": name,
            "role": role,
            "groups": groups,
            "password_hash": hash_password(password),
        }
        for username, name, role, groups, password in DEMO_ACCOUNTS
    ]
    target = ROOT / "data" / "users.json"
    target.write_text(json.dumps({"users": users}, ensure_ascii=False, indent=2) + "\n")
    print(f"{len(users)} comptes écrits dans {target}")


if __name__ == "__main__":
    main()
