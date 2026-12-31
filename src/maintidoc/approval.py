from __future__ import annotations

import hashlib
import json

from maintidoc.security import AuthError, read_payload, sign_payload


def canonical_ticket_payload(
    user_id: str, equipment_id: str, title: str, description: str
) -> dict[str, str]:
    return {
        "description": description.strip(),
        "equipment_id": equipment_id.strip().upper(),
        "title": title.strip(),
        "user_id": user_id.strip(),
    }


def issue_approval_token(
    secret: str,
    user_id: str,
    equipment_id: str,
    title: str,
    description: str,
    ttl_seconds: int = 600,
) -> str:
    payload = canonical_ticket_payload(user_id, equipment_id, title, description)
    return sign_payload(secret, "approval", payload, ttl_seconds)


def validate_approval_token(
    token: str, secret: str, user_id: str, equipment_id: str, title: str, description: str
) -> tuple[bool, str]:
    try:
        payload = read_payload(secret, "approval", token)
    except AuthError as exc:
        return False, f"Approbation refusée : {exc}"
    expected = canonical_ticket_payload(user_id, equipment_id, title, description)
    if {key: payload.get(key) for key in expected} != expected:
        return False, "Le ticket a été modifié après son approbation, ou approuvé par un autre."
    return True, "Approbation valide."


def ticket_idempotency_key(user_id: str, equipment_id: str, title: str, description: str) -> str:
    payload = canonical_ticket_payload(user_id, equipment_id, title, description)
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()
    return hashlib.sha256(encoded).hexdigest()
