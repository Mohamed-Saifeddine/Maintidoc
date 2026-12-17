from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
from typing import Any


def canonical_ticket_payload(
    user_id: str,
    equipment_id: str,
    title: str,
    description: str,
) -> dict[str, str]:
    return {
        "description": description.strip(),
        "equipment_id": equipment_id.strip().upper(),
        "title": title.strip(),
        "user_id": user_id.strip(),
    }


def _encode(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).decode("ascii").rstrip("=")


def _decode(value: str) -> bytes:
    return base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))


def issue_approval_token(
    secret: str,
    user_id: str,
    equipment_id: str,
    title: str,
    description: str,
    ttl_seconds: int = 600,
) -> str:
    payload: dict[str, Any] = canonical_ticket_payload(user_id, equipment_id, title, description)
    payload["expires_at"] = int(time.time()) + ttl_seconds
    encoded_payload = _encode(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    )
    signature = hmac.new(secret.encode(), encoded_payload.encode(), hashlib.sha256).digest()
    return f"{encoded_payload}.{_encode(signature)}"


def validate_approval_token(
    token: str,
    secret: str,
    user_id: str,
    equipment_id: str,
    title: str,
    description: str,
) -> tuple[bool, str]:
    try:
        encoded_payload, encoded_signature = token.split(".", 1)
        supplied_signature = _decode(encoded_signature)
        expected_signature = hmac.new(
            secret.encode(), encoded_payload.encode(), hashlib.sha256
        ).digest()
        if not hmac.compare_digest(supplied_signature, expected_signature):
            return False, "Signature d'approbation invalide."
        payload = json.loads(_decode(encoded_payload))
    except (ValueError, TypeError, json.JSONDecodeError):
        return False, "Jeton d'approbation illisible."

    if int(payload.get("expires_at", 0)) < int(time.time()):
        return False, "Jeton d'approbation expiré."
    expected = canonical_ticket_payload(user_id, equipment_id, title, description)
    actual = {key: payload.get(key) for key in expected}
    if actual != expected:
        return False, "Le ticket a été modifié après son approbation."
    return True, "Approbation valide."


def ticket_idempotency_key(
    user_id: str,
    equipment_id: str,
    title: str,
    description: str,
) -> str:
    payload = canonical_ticket_payload(user_id, equipment_id, title, description)
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()
    return hashlib.sha256(encoded).hexdigest()
