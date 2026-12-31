import io
import os
from datetime import UTC, datetime

import pytest
from conftest import make_info
from fastapi.testclient import TestClient
from PIL import Image

from maintidoc.api import Services, create_app
from maintidoc.models import AgentAnswer, WorkflowStatus
from maintidoc.storage import EVENTS, MetadataStore


class FakeWorkflow:
    def __init__(self):
        self.asked, self.decisions = [], []

    def ask(self, question, user, thread_id, image_path):
        self.asked.append((question, user.username, thread_id, image_path and image_path.exists()))
        self.last_photo = image_path
        return AgentAnswer(answer="Réponse", status=WorkflowStatus.ANSWERED)

    def approve_ticket(self, thread_id, approved, user):
        if thread_id != f"fil-{user.username}":
            raise LookupError("Aucun ticket en attente.")
        self.decisions.append((user.username, approved))
        return AgentAnswer(answer="Créé", status=WorkflowStatus.TICKET_CREATED)


@pytest.fixture
def workflow():
    return FakeWorkflow()


@pytest.fixture
def client(config, workflow):
    client = TestClient(create_app(config, workflow))
    metadata = client.app.state.services.metadata
    for name, group in (("doc_pompe", "equipe-pompes"), ("doc_secret", "responsables")):
        path = config.data_dir / f"{name}.pdf"
        path.write_bytes(b"%PDF-1.4 contenu")
        metadata.save_document(make_info(name, [group], file_key=path.name))
    return client


def headers(client, username: str) -> dict[str, str]:
    response = client.post("/login", json={"username": username, "password": f"pw-{username}"})
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


def test_everything_requires_a_session(client) -> None:
    assert (
        client.post("/login", json={"username": "responsable", "password": "x"}).status_code == 401
    )
    for path in ("/me", "/documents", "/documents/doc_pompe/file", "/images/a/b", "/audit"):
        assert client.get(path).status_code == 401
    assert client.post("/ask", data={"question": "Bonjour", "thread_id": "a"}).status_code == 401


def test_documents_are_filtered_and_opening_is_checked(client) -> None:
    technician, manager = headers(client, "tech.pompes"), headers(client, "responsable")
    listed = client.get("/documents", headers=technician).json()
    assert [document["document_id"] for document in listed] == ["doc_pompe"]
    assert client.get("/documents/doc_pompe/file", headers=technician).status_code == 200
    assert client.get("/documents/doc_secret/file", headers=technician).status_code == 403
    assert client.get("/images/doc_secret/x", headers=technician).status_code == 403
    assert client.get("/documents/doc_secret/file", headers=manager).status_code == 200
    events = client.get("/audit", headers=manager).json()
    assert any(e["target"] == "doc_secret" and not e["allowed"] for e in events)


def test_administration_is_reserved_to_managers(client) -> None:
    technician = headers(client, "tech.pompes")
    for method, path in (("GET", "/audit"), ("GET", "/index/status"), ("POST", "/index/corpus")):
        assert client.request(method, path, headers=technician).status_code == 403


def test_photo_is_validated_then_deleted(client, workflow) -> None:
    session = headers(client, "tech.pompes")
    form = {"question": "Que montre cette photo ?", "thread_id": "fil"}
    bad = client.post("/ask", headers=session, data=form, files={"photo": ("x.png", b"pas image")})
    assert bad.status_code == 422
    buffer = io.BytesIO()
    Image.new("RGB", (20, 20)).save(buffer, "PNG")
    good = client.post(
        "/ask", headers=session, data=form, files={"photo": ("x.png", buffer.getvalue())}
    )
    assert good.status_code == 200
    assert workflow.asked[0][1:] == ("tech.pompes", "fil", True)
    assert not workflow.last_photo.exists()


def test_only_the_author_can_approve(client, workflow) -> None:
    url, body = "/tickets/fil-tech.pompes/decision", {"approved": True}
    assert client.post(url, json=body, headers=headers(client, "responsable")).status_code == 404
    assert client.post(url, json=body, headers=headers(client, "tech.pompes")).status_code == 200
    assert workflow.decisions == [("tech.pompes", True)]


def test_quota_is_per_user(client) -> None:
    client.app.state.services.quota.limit = 1
    form = {"question": "Question", "thread_id": "fil"}
    first, other = headers(client, "tech.pompes"), headers(client, "tech.convoyeurs")
    assert client.post("/ask", data=form, headers=first).status_code == 200
    assert client.post("/ask", data=form, headers=first).status_code == 429
    assert client.post("/ask", data=form, headers=other).status_code == 200


def test_retention_removes_only_expired_photos_and_logs(config) -> None:
    config.uploads_dir.mkdir(parents=True, exist_ok=True)
    names = ["photo_ancienne.png", "photo_recente.png", "manuel.pdf"]
    for name in names:
        (config.uploads_dir / name).write_bytes(b"x")
    for name in (names[0], names[2]):
        os.utime(config.uploads_dir / name, (0, 0))
    store = MetadataStore(config.database_url)
    for _ in range(2):
        store.log_access("tech.pompes", "ouvrir", "doc", True)
    old = datetime(2020, 1, 1, tzinfo=UTC)
    with store.engine.begin() as connection:
        connection.execute(EVENTS.update().where(EVENTS.c.id == 1).values(at=old))

    Services(config)

    assert {p.name for p in config.uploads_dir.iterdir()} == set(names[1:])
    assert len(store.recent_events()) == 1
