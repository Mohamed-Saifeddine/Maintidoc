from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field


class ElementType(str, Enum):
    TEXT = "text"
    TABLE = "table"
    IMAGE = "image"


class RetrievalRoute(str, Enum):
    TEXT = "text"
    IMAGE = "image"
    MULTIMODAL = "multimodal"


class WorkflowStatus(str, Enum):
    ANSWERED = "answered"
    NEEDS_CLARIFICATION = "needs_clarification"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    AWAITING_APPROVAL = "awaiting_approval"
    TICKET_CREATED = "ticket_created"
    TICKET_REJECTED = "ticket_rejected"
    REFUSED = "refused"


class DocumentElement(BaseModel):
    document_id: str
    file_name: str
    page: int = Field(ge=1)
    element_id: str
    element_type: ElementType
    content: str = ""
    image_path: Path | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class DocumentInfo(BaseModel):
    """Fiche d'un document : identité, version, équipement et groupes autorisés."""

    document_id: str
    file_name: str
    title: str
    version: str = "1.0"
    equipment_type: str = "general"
    equipment_model: str | None = None
    groups: list[str] = Field(min_length=1)
    kind: str = "pdf"
    sha256: str = ""
    file_key: str = ""
    pages: int = 0


class Citation(BaseModel):
    document_id: str
    page: int
    element_id: str


class SearchHit(BaseModel):
    document_id: str
    version: str = "1.0"
    title: str = ""
    equipment_type: str = "general"
    equipment_model: str | None = None
    groups: list[str] = Field(default_factory=list)
    file_name: str
    page: int
    element_id: str
    element_type: ElementType
    content: str
    score: float
    image_path: str | None = None

    @property
    def citation(self) -> Citation:
        return Citation(document_id=self.document_id, page=self.page, element_id=self.element_id)

    @property
    def label(self) -> str:
        return f"[{self.file_name}, p. {self.page}, {self.element_id}]"


class IndexingStats(BaseModel):
    document_id: str
    pages: int
    text_chunks: int
    tables: int
    images: int


class TicketDraft(BaseModel):
    equipment_id: str
    title: str = Field(min_length=5, max_length=120)
    description: str = Field(min_length=10, max_length=2000)


class AgentAnswer(BaseModel):
    status: WorkflowStatus = WorkflowStatus.ANSWERED
    answer: str
    route: RetrievalRoute | None = None
    citations: list[Citation] = Field(default_factory=list)
    uncertainties: list[str] = Field(default_factory=list)
    clarification_question: str | None = None
    security_notices: list[str] = Field(default_factory=list)
    run: dict[str, Any] = Field(default_factory=dict)
    sources: list[SearchHit] = Field(default_factory=list)
    tools_used: list[str] = Field(default_factory=list)
    equipment_id: str | None = None
    maintenance_history: list[dict[str, Any]] = Field(default_factory=list)
    open_tickets: list[dict[str, Any]] = Field(default_factory=list)
    proposed_ticket: TicketDraft | None = None
    created_ticket: dict[str, Any] | None = None
    user_image_path: str | None = None
    visual_observation: str | None = None


class RequestPlan(BaseModel):
    route: RetrievalRoute
    needs_history: bool = False
    wants_ticket: bool = False
    equipment_id: str | None = None
    beyond_role: bool = False
    reason: str


class GeneratedResponse(BaseModel):
    status: Literal["answered", "needs_clarification", "insufficient_evidence"]
    answer: str
    citations: list[str] = Field(
        default_factory=list, description="Numéros des sources utilisées, par exemple S1, S3"
    )
    uncertainties: list[str] = Field(default_factory=list)
    clarification_question: str | None = None


class EvidenceVerdict(BaseModel):
    verdict: Literal["supported", "partial", "unsupported"]
    unsupported_claims: list[str] = Field(default_factory=list)
