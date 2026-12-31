"""API FastAPI : connexion, questions, tickets, documents. Tout accès est vérifié ici."""

import hashlib
import io
import threading
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, FastAPI, File, Form, HTTPException, Response, UploadFile
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

from maintidoc.config import Settings
from maintidoc.health import ollama_health
from maintidoc.indexing import ALL_GROUPS, DocumentIndexer, uploaded_info
from maintidoc.mcp_client import MaintenanceMCPClient
from maintidoc.models import AgentAnswer, DocumentInfo
from maintidoc.security import (
    AuthError,
    User,
    UserDirectory,
    issue_session_token,
    user_from_token,
)
from maintidoc.storage import MetadataStore, file_store
from maintidoc.vector_store import QdrantVectorStore
from maintidoc.workflow import DocumentWorkflow

MAX_PDF_BYTES = 50 * 1024 * 1024


class LoginRequest(BaseModel):
    username: str = Field(max_length=100)
    password: str = Field(max_length=200)


class Decision(BaseModel):
    approved: bool


class RateLimiter:
    """Fenêtre glissante en mémoire : suffisante pour une API à un seul processus."""

    def __init__(self, limit: int, seconds: int) -> None:
        self.limit, self.seconds = limit, seconds
        self.calls: dict[str, deque[float]] = defaultdict(deque)
        self.lock = threading.Lock()

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        with self.lock:
            calls = self.calls[key]
            while calls and now - calls[0] > self.seconds:
                calls.popleft()
            if len(calls) >= self.limit:
                return False
            calls.append(now)
            return True


class Services:
    """Dépendances lourdes, créées au premier usage pour un démarrage rapide."""

    def __init__(self, config: Settings, workflow: DocumentWorkflow | None = None) -> None:
        config.ensure_directories()
        self.config = config
        self.users = UserDirectory(config.users_path)
        self.metadata = MetadataStore(config.database_url)
        self.files = file_store(config)
        self.metadata.purge(config.log_retention_days)
        purge_photos(config)
        self.quota = RateLimiter(config.user_requests_per_hour, 3600)
        self.login_limit = RateLimiter(10, 300)
        # Un seul GPU : les demandes sont traitées l'une après l'autre.
        self.gpu = threading.Lock()
        self.index_state: dict[str, Any] = {"running": False, "message": "", "progress": 0.0}
        self._workflow = workflow
        self._lock = threading.Lock()

    @property
    def workflow(self) -> DocumentWorkflow:
        with self._lock:
            if self._workflow is None:
                self._workflow = DocumentWorkflow(self.config, metadata=self.metadata)
            return self._workflow


def purge_photos(config: Settings) -> None:
    """Supprime les photos envoyées à l'API après leur durée de conservation."""
    limit = time.time() - config.photo_retention_days * 86400
    for path in config.uploads_dir.glob("photo_*.png"):
        if path.stat().st_mtime < limit:
            path.unlink()


def normalise_photo(content: bytes, config: Settings) -> Path:
    if len(content) > config.max_image_bytes:
        raise HTTPException(413, "L'image dépasse la taille maximale.")
    try:
        with Image.open(io.BytesIO(content)) as image:
            if image.width * image.height > config.max_image_pixels:
                raise HTTPException(413, "L'image contient trop de pixels.")
            normalised = image.convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise HTTPException(422, "Le fichier envoyé n'est pas une image valide.") from exc
    target = config.uploads_dir / f"photo_{hashlib.sha256(content).hexdigest()[:20]}.png"
    # Réécrire l'image supprime aussi ses métadonnées (position, appareil).
    normalised.save(target, format="PNG")
    return target


def create_app(config: Settings, workflow: DocumentWorkflow | None = None) -> FastAPI:
    app = FastAPI(title="MAINTiDOC", version="1.0")
    services = Services(config, workflow)
    app.state.services = services
    bearer = HTTPBearer(auto_error=False)

    def current_user(
        credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
    ) -> User:
        if credentials is None:
            raise HTTPException(401, "Connexion requise.")
        try:
            return user_from_token(config.approval_secret, services.users, credentials.credentials)
        except AuthError as exc:
            raise HTTPException(401, f"Session refusée : {exc}") from exc

    def manager(user: Annotated[User, Depends(current_user)]) -> User:
        if not user.is_manager:
            services.metadata.log_access(user.username, "administration", "index", False)
            raise HTTPException(403, "Action réservée aux responsables.")
        return user

    CurrentUser = Annotated[User, Depends(current_user)]
    Manager = Annotated[User, Depends(manager)]

    def allowed_document(user: User, document_id: str, action: str) -> DocumentInfo:
        document = services.metadata.get_document(document_id)
        if document is None:
            raise HTTPException(404, "Document introuvable.")
        allowed = bool(set(document.groups) & set(user.groups))
        services.metadata.log_access(user.username, action, document_id, allowed)
        if not allowed:
            raise HTTPException(403, "Accès refusé à ce document.")
        return document

    @app.get("/health")
    def health() -> dict[str, Any]:
        ollama, models = ollama_health(config)
        required = [config.embed_model, config.vision_model, config.agent_model]
        return {"ollama": ollama, "models": {name: name in models for name in required}}

    @app.post("/login")
    def login(request: LoginRequest) -> dict[str, Any]:
        if not services.login_limit.allow(request.username):
            raise HTTPException(429, "Trop de tentatives. Réessayez dans quelques minutes.")
        user = services.users.authenticate(request.username, request.password)
        services.metadata.log_access(request.username, "connexion", "api", user is not None)
        if user is None:
            raise HTTPException(401, "Identifiants incorrects.")
        token = issue_session_token(config.approval_secret, user.username, config.session_minutes)
        return {"access_token": token, "token_type": "bearer", "user": user}

    @app.get("/me")
    def me(user: CurrentUser) -> User:
        return user

    @app.post("/ask")
    def ask(
        user: CurrentUser,
        question: Annotated[str, Form(min_length=2, max_length=config.max_question_chars)],
        thread_id: Annotated[str, Form(min_length=1, max_length=80)],
        photo: Annotated[UploadFile | None, File()] = None,
    ) -> AgentAnswer:
        if not services.quota.allow(user.username):
            raise HTTPException(429, "Quota horaire de questions atteint.")
        path = None
        if photo:
            path = normalise_photo(photo.file.read(config.max_image_bytes + 1), config)
        try:
            with services.gpu:
                result = services.workflow.ask(question, user, thread_id, path)
        finally:
            if path:
                path.unlink(missing_ok=True)  # La photo n'est pas conservée après l'analyse.
        return result.model_copy(update={"user_image_path": None})

    @app.post("/tickets/{thread_id}/decision")
    def decide(thread_id: str, decision: Decision, user: CurrentUser) -> AgentAnswer:
        try:
            result = services.workflow.approve_ticket(thread_id, decision.approved, user)
        except LookupError as exc:
            raise HTTPException(404, str(exc)) from exc
        action = "ticket_approuve" if decision.approved else "ticket_refuse"
        services.metadata.log_access(user.username, action, result.equipment_id or "", True)
        return result.model_copy(update={"user_image_path": None})

    @app.get("/equipment/{equipment_id}/tickets")
    def open_tickets(equipment_id: str, user: CurrentUser) -> dict[str, Any]:
        token = issue_session_token(config.approval_secret, user.username, 2)
        try:
            return MaintenanceMCPClient(config).get_open_tickets(equipment_id, token)
        except RuntimeError as exc:
            services.metadata.log_access(user.username, "tickets", equipment_id, False)
            raise HTTPException(403, str(exc)) from exc

    @app.get("/documents")
    def documents(user: CurrentUser) -> list[DocumentInfo]:
        return services.metadata.list_documents(user.groups)

    @app.get("/documents/{document_id}/file")
    def document_file(document_id: str, user: CurrentUser) -> Response:
        document = allowed_document(user, document_id, "ouvrir_document")
        return Response(
            services.files.read(document.file_key),
            media_type="application/pdf",
            headers={"Content-Disposition": f'inline; filename="{document.document_id}.pdf"'},
        )

    @app.get("/images/{document_id}/{element_id}")
    def image_file(document_id: str, element_id: str, user: CurrentUser) -> Response:
        allowed_document(user, document_id, "ouvrir_image")
        hit = QdrantVectorStore(config).find_image(document_id, element_id)
        if hit is None or not hit.image_path:
            raise HTTPException(404, "Image introuvable.")
        with Image.open(io.BytesIO(services.files.read(hit.image_path))) as image:
            buffer = io.BytesIO()
            image.convert("RGB").save(buffer, format="PNG")
        return Response(buffer.getvalue(), media_type="image/png")

    def run_indexing(job) -> dict[str, Any]:
        if services.index_state["running"]:
            raise HTTPException(409, "Une indexation est déjà en cours.")
        services.index_state = {"running": True, "message": "Démarrage", "progress": 0.0}

        def progress(message: str, value: float) -> None:
            services.index_state.update(message=message, progress=value)

        def work() -> None:
            try:
                with services.gpu:
                    job(DocumentIndexer(config), progress)
            except Exception as exc:
                services.index_state.update(message=f"Échec : {exc}")
            finally:
                services.index_state["running"] = False

        threading.Thread(target=work, daemon=True).start()
        return services.index_state

    @app.post("/index/corpus", status_code=202)
    def index_corpus(user: Manager) -> dict[str, Any]:
        services.metadata.log_access(user.username, "indexer", "corpus", True)
        return run_indexing(lambda indexer, progress: indexer.index_corpus(progress))

    @app.post("/index/document", status_code=202)
    def index_document(
        user: Manager,
        pdf: Annotated[UploadFile, File()],
        groups: Annotated[list[str], Form()],
        title: Annotated[str, Form(max_length=200)] = "",
        equipment_type: Annotated[str, Form(max_length=60)] = "general",
    ) -> dict[str, Any]:
        content = pdf.file.read(MAX_PDF_BYTES + 1)
        if len(content) > MAX_PDF_BYTES:
            raise HTTPException(413, "Le PDF dépasse 50 Mo.")
        if not content.startswith(b"%PDF-"):
            raise HTTPException(422, "Le fichier n'est pas un PDF.")
        if not groups or not set(groups) <= set(ALL_GROUPS):
            raise HTTPException(422, "Groupes d'accès invalides.")
        path = config.uploads_dir / f"{hashlib.sha256(content).hexdigest()[:20]}.pdf"
        path.write_bytes(content)
        info = uploaded_info(path, title or Path(pdf.filename or "").stem, equipment_type, groups)
        services.metadata.log_access(user.username, "indexer", info.document_id, True)
        return run_indexing(lambda indexer, progress: indexer.index(path, info, progress))

    @app.get("/index/status")
    def index_status(_user: Manager) -> dict[str, Any]:
        return {**services.index_state, "counts": QdrantVectorStore(config).counts()}

    @app.get("/audit")
    def audit(_user: Manager) -> list[dict[str, Any]]:
        return services.metadata.recent_events()

    return app


def build() -> FastAPI:
    """Point d'entrée : uvicorn --factory maintidoc.api:build"""
    from maintidoc.config import settings

    return create_app(settings)
