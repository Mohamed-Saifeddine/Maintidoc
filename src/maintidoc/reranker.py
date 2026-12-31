"""Reclassement des passages par un petit cross-encoder multilingue (Apache 2.0)."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from threading import Lock

from maintidoc.config import Settings
from maintidoc.models import SearchHit

# Écrit par scripts/train_reranker.py : meilleure variante sur la validation.
SELECTION_FILE = "models/reranker/selection.json"


class Reranker:
    def __init__(self, source: str) -> None:
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(source, max_length=512, device="cpu")
        self.lock = Lock()

    def scores(self, question: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        with self.lock:
            return self.model.predict(
                [(question, passage) for passage in passages],
                batch_size=16,
                show_progress_bar=False,
            ).tolist()


@lru_cache(maxsize=2)
def _load(source: str) -> Reranker:
    return Reranker(source)


def reranker_source(config: Settings) -> str | None:
    """Modèle à utiliser : réglage explicite, sinon variante retenue sur la validation."""
    if not config.reranker_enabled:
        return None
    if config.reranker_checkpoint:
        return str((config.root_dir / config.reranker_checkpoint).resolve())
    selection = config.root_dir / SELECTION_FILE
    if selection.exists():
        variant = json.loads(selection.read_text(encoding="utf-8"))["variant"]
        adapted = selection.parent / "adapte"
        if variant == "adapte" and (adapted / "config.json").exists():
            return str(adapted)
        # Les poids adaptés ne sont pas dans Git. Sans eux, l'ordre de la recherche est gardé :
        # sur la validation comme sur le test, il fait mieux que le modèle d'origine.
        if variant != "origine":
            return None
    return config.reranker_model


def reranker_version(config: Settings) -> str:
    source = reranker_source(config)
    if source is None:
        return "aucun"
    return f"adapte:{Path(source).name}" if Path(source).is_absolute() else source


def rerank(question: str, hits: list[SearchHit], limit: int, config: Settings) -> list[SearchHit]:
    """Trie les candidats ; le score de similarité Qdrant reste celui du contrôle de preuves."""
    source = reranker_source(config)
    if source is None or len(hits) < 2:
        return hits[:limit]
    scores = _load(source).scores(question, [hit.content for hit in hits])
    order = sorted(range(len(hits)), key=scores.__getitem__, reverse=True)
    return [hits[index] for index in order[:limit]]
