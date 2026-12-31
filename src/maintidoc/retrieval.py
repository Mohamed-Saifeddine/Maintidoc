from __future__ import annotations

import re
from pathlib import Path

from maintidoc.config import Settings
from maintidoc.embeddings import ClipEncoder, OllamaTextEmbedder
from maintidoc.models import RetrievalRoute, SearchHit
from maintidoc.reranker import rerank, reranker_source
from maintidoc.vector_store import QdrantVectorStore

PAGE_REFERENCE = re.compile(
    r"\b(?:pages?|p\.)\s*(\d{1,4}(?:\s*(?:,|et|à|-|–)\s*\d{1,4})*)", re.IGNORECASE
)


def pages_from_question(question: str) -> list[int]:
    """Pages nommées dans la question : « page 16 », « pages 3 et 5 », « pages 3 à 5 »."""
    pages: set[int] = set()
    for reference in PAGE_REFERENCE.findall(question):
        for start, end in re.findall(r"(\d+)(?:\s*(?:à|-|–)\s*(\d+))?", reference):
            first, last = int(start), int(end or start)
            pages.update(range(first, last + 1) if first <= last <= first + 50 else (first, last))
    return sorted(pages)


def reciprocal_rank_fusion(result_sets: list[list[SearchHit]], k: int = 60) -> list[SearchHit]:
    scores: dict[str, float] = {}
    hits: dict[str, SearchHit] = {}
    for result_set in result_sets:
        for rank, hit in enumerate(result_set, start=1):
            key = f"{hit.document_id}:{hit.element_id}"
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
            hits.setdefault(key, hit)
    ordered = sorted(scores, key=scores.get, reverse=True)
    return [hits[key] for key in ordered]


class MultimodalRetriever:
    """Recherche limitée aux groupes de l'utilisateur dès la requête Qdrant."""

    def __init__(self, config: Settings) -> None:
        config.ensure_directories()
        self.config = config
        self.text_embedder = OllamaTextEmbedder(config)
        self.clip = ClipEncoder(config)
        self.store = QdrantVectorStore(config)

    def search_text(
        self,
        query: str,
        groups: list[str],
        limit: int | None = None,
        equipment: list[str] | None = None,
    ) -> list[SearchHit]:
        limit = limit or self.config.text_top_k
        candidates = (
            max(limit, self.config.reranker_candidates) if reranker_source(self.config) else limit
        )
        hits = self.store.search_text(
            self.text_embedder.embed_query(query),
            candidates,
            groups,
            pages_from_question(query),
            equipment,
        )
        return rerank(query, hits, limit, self.config)

    def search_images(
        self,
        query: str,
        groups: list[str],
        limit: int | None = None,
        equipment: list[str] | None = None,
    ) -> list[SearchHit]:
        limit = limit or self.config.image_top_k
        hits = self.store.search_images(
            self.clip.embed_text(query),
            max(limit, 12),
            groups,
            pages_from_question(query),
            equipment,
        )
        # Les descriptions et textes OCR des images sont reclassés comme les passages.
        return rerank(query, hits, limit, self.config)

    def search_similar_images(
        self, image: Path, groups: list[str], equipment: list[str] | None = None
    ) -> list[SearchHit]:
        vector = self.clip.embed_images([image])[0]
        return self.store.search_images(
            vector, self.config.image_top_k, groups, equipment=equipment
        )

    def search(
        self,
        query: str,
        route: RetrievalRoute,
        groups: list[str],
        user_image: Path | None = None,
        limit: int = 6,
        equipment: list[str] | None = None,
    ) -> list[SearchHit]:
        """Si l'équipement est connu, seuls ses documents sont cherchés : un même voyant a un
        autre sens sur un autre modèle."""
        if route == RetrievalRoute.TEXT:
            return self.search_text(query, groups, equipment=equipment)
        if route == RetrievalRoute.IMAGE:
            return self.search_images(query, groups, equipment=equipment)
        results = [
            self.search_text(query, groups, equipment=equipment),
            self.search_images(query, groups, equipment=equipment),
        ]
        if user_image:
            results.append(self.search_similar_images(user_image, groups, equipment))
        return reciprocal_rank_fusion(results)[:limit]
