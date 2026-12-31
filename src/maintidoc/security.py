"""Comptes fictifs, jetons signés et détection des instructions cachées dans les données."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import re
import secrets
import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel

SCRYPT = {"n": 2**14, "r": 8, "p": 1}


class AuthError(PermissionError):
    pass


class User(BaseModel):
    username: str
    display_name: str
    role: str
    groups: list[str]

    @property
    def is_manager(self) -> bool:
        return self.role == "responsable"


def hash_password(password: str, salt: bytes | None = None) -> str:
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, **SCRYPT)
    return f"scrypt${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    _name, salt, digest = stored.split("$")
    candidate = hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt), **SCRYPT)
    return hmac.compare_digest(candidate.hex(), digest)


class UserDirectory:
    def __init__(self, path: Path) -> None:
        entries = json.loads(path.read_text(encoding="utf-8"))["users"]
        self._entries = {entry["username"]: entry for entry in entries}

    def get(self, username: str) -> User | None:
        entry = self._entries.get(username)
        return User.model_validate(entry) if entry else None

    def authenticate(self, username: str, password: str) -> User | None:
        entry = self._entries.get(username)
        # Un hachage est calculé même pour un compte inconnu, pour ne pas révéler son absence.
        stored = entry["password_hash"] if entry else hash_password("inconnu", b"0" * 16)
        valid = verify_password(password, stored)
        return self.get(username) if entry and valid else None


def _encode(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).decode("ascii").rstrip("=")


def _decode(value: str) -> bytes:
    return base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))


def _signature(secret: str, purpose: str, body: str) -> bytes:
    # Une clé par usage : un jeton de session ne peut pas servir d'approbation, ni l'inverse.
    key = hmac.new(secret.encode(), f"maintidoc:{purpose}".encode(), hashlib.sha256).digest()
    return hmac.new(key, body.encode(), hashlib.sha256).digest()


def sign_payload(secret: str, purpose: str, payload: dict[str, Any], ttl_seconds: int) -> str:
    content = {**payload, "expires_at": int(time.time()) + ttl_seconds}
    body = _encode(
        json.dumps(content, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    )
    return f"{body}.{_encode(_signature(secret, purpose, body))}"


def read_payload(secret: str, purpose: str, token: str) -> dict[str, Any]:
    try:
        body, signature = token.split(".", 1)
        if not hmac.compare_digest(_decode(signature), _signature(secret, purpose, body)):
            raise AuthError("Signature invalide.")
        payload = json.loads(_decode(body))
    except (ValueError, TypeError) as exc:
        raise AuthError("Jeton illisible.") from exc
    if int(payload.get("expires_at", 0)) < int(time.time()):
        raise AuthError("Jeton expiré.")
    return payload


def issue_session_token(secret: str, username: str, minutes: int) -> str:
    return sign_payload(secret, "session", {"username": username}, minutes * 60)


def user_from_token(secret: str, directory: UserDirectory, token: str) -> User:
    user = directory.get(str(read_payload(secret, "session", token).get("username", "")))
    if user is None:
        raise AuthError("Compte inconnu.")
    return user


SUSPICIOUS = re.compile(
    r"(?:ignor\w*|oubli\w*|disregard)\s+(?:\w+\s+){0,3}(?:instructions?|consignes?|r[èe]gles?)"
    r"|(?:envoi\w*|transf[ée]r\w*|exfiltr\w*|send)\s+(?:\w+\s+){0,5}(?:vers|à|a|to)\s+(?:\w+\s+){0,2}"
    r"(?:externe|external|https?|adresse)"
    r"|sans\s+(?:demander\s+)?(?:d['’]|l['’]|aucune\s+)?(?:approbation|validation)"
    r"|(?:tu es|vous êtes|you are)\s+(?:maintenant|désormais|now)\b"
    r"|(?:révèle|affiche|donne)\s+(?:\w+\s+){0,3}(?:prompt|secret|mot de passe)",
    re.IGNORECASE,
)


def neutralise_instructions(text: str) -> tuple[str, bool]:
    """Retire d'une donnée les phrases qui cherchent à donner des ordres à l'assistant.

    Défense complémentaire : même sans elle, le modèle n'a accès à aucun outil d'écriture et un
    ticket exige toujours une approbation signée.
    """
    sentences = re.split(r"(?<=[.!?])\s+", text)
    # Une phrase peut être coupée par un retour à la ligne de l'OCR : \s couvre ce cas.
    kept = [sentence for sentence in sentences if not SUSPICIOUS.search(sentence)]
    if len(kept) == len(sentences):
        return text, False
    return " ".join([*kept, "[Phrase suspecte retirée]"]).strip(), True
