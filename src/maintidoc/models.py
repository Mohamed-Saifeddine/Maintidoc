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


class DocumentElement(BaseModel):
    document_id: str
    file_name: str
    page: int = Field(ge=1)
    element_id: str
    element_type: ElementType
    content: str = ""
    image_path: Path | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class SearchHit(BaseModel):
    document_id: str
    file_name: str
    page: int
    element_id: str
    element_type: ElementType
    content: str
    score: float
    image_path: str | None = None

    @property
    def citation(self) -> str:
        return f"[{self.file_name}, p. {self.page}, {self.element_id}]"


class IndexingStats(BaseModel):
    document_id: str
    pages: int
    text_chunks: int
    tables: int
    images: int


class AgentAnswer(BaseModel):
    status: WorkflowStatus = WorkflowStatus.ANSWERED
    answer: str
    route: RetrievalRoute | None = None
    citations: list[str] = Field(default_factory=list)
    uncertainties: list[str] = Field(default_factory=list)
    clarification_question: str | None = None
    sources: list[SearchHit] = Field(default_factory=list)
    tools_used: list[str] = Field(default_factory=list)


class RouteDecision(BaseModel):
    route: RetrievalRoute
    reason: str


class GeneratedResponse(BaseModel):
    status: Literal["answered", "needs_clarification", "insufficient_evidence"]
    answer: str
    citations: list[str] = Field(default_factory=list)
    uncertainties: list[str] = Field(default_factory=list)
    clarification_question: str | None = None
