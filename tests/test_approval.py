from maintidoc.approval import (
    issue_approval_token,
    ticket_idempotency_key,
    validate_approval_token,
)


def test_approval_token_is_bound_to_exact_ticket_content() -> None:
    token = issue_approval_token(
        "secret", "user-1", "PUMP-A-001", "Contrôle moteur", "Vérifier la température."
    )
    valid, _ = validate_approval_token(
        token,
        "secret",
        "user-1",
        "PUMP-A-001",
        "Contrôle moteur",
        "Vérifier la température.",
    )
    modified, reason = validate_approval_token(
        token,
        "secret",
        "user-1",
        "PUMP-A-001",
        "Remplacement moteur",
        "Vérifier la température.",
    )
    assert valid
    assert not modified
    assert "modifié" in reason


def test_idempotency_key_is_stable_for_same_ticket() -> None:
    first = ticket_idempotency_key("user", "PUMP-A-001", "Titre", "Description")
    second = ticket_idempotency_key("user", "pump-a-001", "Titre", "Description")
    assert first == second
