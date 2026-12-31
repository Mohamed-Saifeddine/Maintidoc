"""Métadonnées (SQLite ou PostgreSQL) et fichiers (dossier data/ ou MinIO)."""

from __future__ import annotations

import hashlib
import mimetypes
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import sqlalchemy as sa

from maintidoc.config import Settings
from maintidoc.models import DocumentInfo

_METADATA = sa.MetaData()
DOCUMENTS = sa.Table(
    "documents",
    _METADATA,
    sa.Column("document_id", sa.String(200), primary_key=True),
    sa.Column("info", sa.JSON, nullable=False),
    sa.Column("indexed_at", sa.DateTime(timezone=True), nullable=False),
)
EVENTS = sa.Table(
    "access_events",
    _METADATA,
    sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
    sa.Column("at", sa.DateTime(timezone=True), nullable=False),
    sa.Column("username", sa.String(100), nullable=False),
    sa.Column("action", sa.String(60), nullable=False),
    sa.Column("target", sa.String(300), nullable=False),
    sa.Column("allowed", sa.Boolean, nullable=False),
)
RUNS = sa.Table(
    "runs",
    _METADATA,
    sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
    sa.Column("at", sa.DateTime(timezone=True), nullable=False),
    sa.Column("username", sa.String(100), nullable=False),
    sa.Column("status", sa.String(40), nullable=False),
    # Versions, durées et compteurs uniquement : jamais la question ni la réponse.
    sa.Column("details", sa.JSON, nullable=False),
)


class MetadataStore:
    def __init__(self, database_url: str) -> None:
        if database_url.startswith("sqlite:///"):
            Path(database_url.removeprefix("sqlite:///")).parent.mkdir(parents=True, exist_ok=True)
        self.engine = sa.create_engine(database_url, pool_pre_ping=True)
        _METADATA.create_all(self.engine)

    def save_document(self, info: DocumentInfo) -> None:
        with self.engine.begin() as connection:
            connection.execute(
                sa.delete(DOCUMENTS).where(DOCUMENTS.c.document_id == info.document_id)
            )
            connection.execute(
                sa.insert(DOCUMENTS).values(
                    document_id=info.document_id,
                    info=info.model_dump(),
                    indexed_at=datetime.now(UTC),
                )
            )

    def get_document(self, document_id: str) -> DocumentInfo | None:
        with self.engine.connect() as connection:
            row = connection.execute(
                sa.select(DOCUMENTS.c.info).where(DOCUMENTS.c.document_id == document_id)
            ).first()
        return DocumentInfo.model_validate(row.info) if row else None

    def list_documents(self, groups: list[str] | None = None) -> list[DocumentInfo]:
        with self.engine.connect() as connection:
            rows = connection.execute(
                sa.select(DOCUMENTS.c.info).order_by(DOCUMENTS.c.document_id)
            ).all()
        documents = [DocumentInfo.model_validate(row.info) for row in rows]
        if groups is None:
            return documents
        return [document for document in documents if set(document.groups) & set(groups)]

    def log_access(self, username: str, action: str, target: str, allowed: bool) -> None:
        with self.engine.begin() as connection:
            connection.execute(
                sa.insert(EVENTS).values(
                    at=datetime.now(UTC),
                    username=username[:100],
                    action=action,
                    target=target[:300],
                    allowed=allowed,
                )
            )

    def log_run(self, username: str, status: str, details: dict[str, Any]) -> None:
        with self.engine.begin() as connection:
            connection.execute(
                sa.insert(RUNS).values(
                    at=datetime.now(UTC), username=username, status=status, details=details
                )
            )

    def recent_events(self, limit: int = 50) -> list[dict[str, Any]]:
        with self.engine.connect() as connection:
            rows = connection.execute(sa.select(EVENTS).order_by(EVENTS.c.id.desc()).limit(limit))
            return [dict(row._mapping) for row in rows]

    def purge(self, days: int) -> None:
        """Applique la durée de conservation aux journaux."""
        limit = datetime.now(UTC) - timedelta(days=days)
        with self.engine.begin() as connection:
            for table in (EVENTS, RUNS):
                connection.execute(sa.delete(table).where(table.c.at < limit))

    def index_version(self, config: Settings) -> str:
        """Empreinte du corpus indexé et des réglages d'indexation."""
        parts = [config.embed_model, config.clip_model, str(config.chunk_size)]
        parts += [f"{d.document_id}:{d.version}:{d.sha256}" for d in self.list_documents()]
        return hashlib.sha256("|".join(parts).encode()).hexdigest()[:12]


def portable_path(path: Path, data_dir: Path) -> str:
    """Chemin à stocker : relatif à data/ pour que l'index survive à un déplacement du projet."""
    resolved, root = path.resolve(), data_dir.resolve()
    return resolved.relative_to(root).as_posix() if resolved.is_relative_to(root) else str(resolved)


class LocalFileStore:
    def __init__(self, data_dir: Path) -> None:
        self.root = data_dir.resolve()

    def save(self, path: Path) -> str:
        return portable_path(path, self.root)

    def read(self, key: str) -> bytes:
        path = Path(key)
        if path.is_absolute() and "extracted" in path.parts:
            # Ancien index : chemin absolu, peut-être d'un autre emplacement du projet.
            path = Path(*path.parts[path.parts.index("extracted") :])
        resolved = (self.root / path).resolve()
        if not resolved.is_relative_to(self.root):
            raise PermissionError("Chemin hors du dossier de données.")
        return resolved.read_bytes()


class MinioFileStore:
    def __init__(self, config: Settings) -> None:
        from minio import Minio

        self.root = config.data_dir
        self.bucket = config.minio_bucket
        self.client = Minio(
            config.minio_endpoint,
            access_key=config.minio_access_key,
            secret_key=config.minio_secret_key,
            secure=False,
        )
        if not self.client.bucket_exists(self.bucket):
            self.client.make_bucket(self.bucket)

    def save(self, path: Path) -> str:
        key = portable_path(path, self.root).lstrip("/")
        content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        self.client.fput_object(self.bucket, key, str(path), content_type=content_type)
        return key

    def read(self, key: str) -> bytes:
        response = self.client.get_object(self.bucket, key)
        try:
            return response.read()
        finally:
            response.close()
            response.release_conn()


def file_store(config: Settings) -> LocalFileStore | MinioFileStore:
    return MinioFileStore(config) if config.minio_endpoint else LocalFileStore(config.data_dir)
