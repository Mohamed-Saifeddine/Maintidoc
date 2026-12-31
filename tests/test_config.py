from maintidoc.config import LEGACY_DEMO_SECRET, Settings, load_approval_secret


def test_secret_is_generated_once_and_private(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("MAINTENANCE_APPROVAL_SECRET", raising=False)
    path = tmp_path / "data" / ".approval_secret"
    first = load_approval_secret(path)
    assert len(first) >= 32
    assert load_approval_secret(path) == first
    assert path.stat().st_mode & 0o077 == 0


def test_published_demo_secret_is_never_used(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("MAINTENANCE_APPROVAL_SECRET", LEGACY_DEMO_SECRET)
    assert load_approval_secret(tmp_path / "secret") != LEGACY_DEMO_SECRET


def test_configured_secret_wins_and_stays_out_of_repr(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("MAINTENANCE_APPROVAL_SECRET", "valeur-locale")
    assert load_approval_secret(tmp_path / "secret") == "valeur-locale"
    assert not (tmp_path / "secret").exists()
    assert "valeur-locale" not in repr(Settings())
