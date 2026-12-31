"""Appels aux modèles Ollama, avec les budgets du cahier des charges."""

from __future__ import annotations

import base64
import io
import time
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TypeVar

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from PIL import Image
from pydantic import BaseModel

from maintidoc.config import Settings

Schema = TypeVar("Schema", bound=BaseModel)


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class Budget:
    """Compteurs d'une demande. L'attente d'une approbation humaine n'est pas comptée."""

    max_model_calls: int
    max_mcp_calls: int
    max_seconds: float
    model_calls: int = 0
    mcp_calls: int = 0
    started: float = field(default_factory=time.monotonic)

    @property
    def elapsed(self) -> float:
        return time.monotonic() - self.started

    @property
    def remaining(self) -> float:
        return self.max_seconds - self.elapsed

    def model_call(self) -> None:
        if self.model_calls >= self.max_model_calls:
            raise BudgetExceeded(f"Budget de {self.max_model_calls} appels au modèle atteint.")
        self.check_time()
        self.model_calls += 1

    def mcp_call(self) -> None:
        if self.mcp_calls >= self.max_mcp_calls:
            raise BudgetExceeded(f"Budget de {self.max_mcp_calls} appels MCP atteint.")
        self.check_time()
        self.mcp_calls += 1

    def check_time(self) -> None:
        if self.remaining <= 0:
            raise BudgetExceeded(f"Budget de {self.max_seconds:.0f} secondes atteint.")


CURRENT_BUDGET: ContextVar[Budget] = ContextVar("maintidoc_budget")


def encode_image(content: bytes, max_side: int = 896) -> str:
    """Réduit l'image avant l'envoi : la taille en pixels fixe le nombre de tokens visuels."""
    with Image.open(io.BytesIO(content)) as image:
        image = image.convert("RGB")
        image.thumbnail((max_side, max_side))
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=88)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


class ModelGateway:
    def __init__(self, config: Settings) -> None:
        self.config = config
        common = {
            "base_url": config.ollama_base_url,
            "temperature": 0,
            "num_predict": config.agent_num_predict,
            "num_ctx": 8192,
            "keep_alive": "10m",
            "client_kwargs": {"timeout": config.max_seconds},
        }
        self.agent = ChatOllama(
            model=config.agent_model, reasoning=config.agent_reasoning, **common
        )
        self.vision = ChatOllama(model=config.vision_model, **common)

    def _stream(self, model, system: str, user: str, images: list[bytes]) -> str:
        budget = CURRENT_BUDGET.get()
        budget.model_call()
        content = [{"type": "text", "text": user}] + [
            {"type": "image_url", "image_url": f"data:image/jpeg;base64,{encode_image(image)}"}
            for image in images
        ]
        text = ""
        # Lecture en flux : la génération est coupée dès que le temps imparti est écoulé.
        for chunk in model.stream([SystemMessage(content=system), HumanMessage(content=content)]):
            text += str(chunk.content)
            budget.check_time()
        return text

    def structured(
        self, schema: type[Schema], system: str, user: str, images: list[bytes] | None = None
    ) -> Schema:
        model = self.agent.bind(format=schema.model_json_schema())
        return schema.model_validate_json(self._stream(model, system, user, images or []))

    def describe(self, system: str, user: str, image: bytes) -> str:
        observation = self._stream(self.vision, system, user, [image]).strip()
        if not observation:
            raise RuntimeError("Le modèle vision n'a produit aucune observation.")
        return observation
