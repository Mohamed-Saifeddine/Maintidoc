import json
import os

# Évite que l'import de la configuration génère un secret dans data/ pendant les tests.
os.environ.setdefault("MAINTENANCE_APPROVAL_SECRET", "secret-reserve-aux-tests")

import pytest

from maintidoc.config import Settings
from maintidoc.models import DocumentInfo
from maintidoc.security import User, hash_password

POMPES = User(username="tech.pompes", display_name="P", role="technicien", groups=["equipe-pompes"])
CONVOYEURS = User(
    username="tech.convoyeurs", display_name="C", role="technicien", groups=["equipe-convoyeurs"]
)
RESPONSABLE = User(
    username="responsable",
    display_name="R",
    role="responsable",
    groups=["equipe-pompes", "equipe-convoyeurs", "responsables"],
)


def make_info(document_id="manuel_pump_a", groups=("equipe-pompes",), **values) -> DocumentInfo:
    return DocumentInfo(
        document_id=document_id,
        file_name=f"{document_id}.pdf",
        title=f"Titre {document_id}",
        groups=list(groups),
        **values,
    )


@pytest.fixture
def config(tmp_path) -> Settings:
    users = [
        {**user.model_dump(), "password_hash": hash_password(f"pw-{user.username}")}
        for user in (POMPES, CONVOYEURS, RESPONSABLE)
    ]
    (tmp_path / "users.json").write_text(json.dumps({"users": users}), encoding="utf-8")
    seed = {
        "equipment": [
            {"equipment_id": "PUMP-A-001", "group": "equipe-pompes"},
            {"equipment_id": "CONVEYOR-B-014", "group": "equipe-convoyeurs"},
        ],
        "history": [
            {
                "equipment_id": "PUMP-A-001",
                "occurred_at": "2026-11-03T14:10:00Z",
                "summary": "Contrôle du voyant orange.",
                "technician": "demo",
            }
        ],
    }
    (tmp_path / "seed.json").write_text(json.dumps(seed), encoding="utf-8")
    return Settings(
        data_dir=tmp_path,
        qdrant_path=tmp_path / "qdrant",
        extracted_dir=tmp_path / "extracted",
        uploads_dir=tmp_path / "uploads",
        users_path=tmp_path / "users.json",
        maintenance_db_path=tmp_path / "maintenance.db",
        maintenance_seed_path=tmp_path / "seed.json",
        database_url=f"sqlite:///{tmp_path}/meta.db",
        approval_secret="secret-de-test",
        text_embedding_size=2,
        image_embedding_size=2,
        reranker_enabled=False,
        qdrant_url=None,
        minio_endpoint="",
    )
