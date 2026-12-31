from __future__ import annotations

import atexit
import uuid
from functools import lru_cache

from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import UnexpectedResponse

from maintidoc.config import Settings
from maintidoc.models import DocumentElement, DocumentInfo, SearchHit

_OPEN_CLIENTS: list[QdrantClient] = []


@atexit.register
def _close_clients() -> None:
    for client in _OPEN_CLIENTS:
        client.close()


@lru_cache(maxsize=4)
def _shared_client(url: str | None, api_key: str | None, local_path: str) -> QdrantClient:
    """Partage le client local pour éviter plusieurs verrous sur le même dossier."""
    if url:
        client = QdrantClient(url=url, api_key=api_key)
    else:
        client = QdrantClient(path=local_path, force_disable_check_same_thread=True)
    _OPEN_CLIENTS.append(client)
    return client


class QdrantVectorStore:
    def __init__(self, config: Settings) -> None:
        self.config = config
        self.client = _shared_client(
            config.qdrant_url,
            config.qdrant_api_key,
            str(config.qdrant_path),
        )
        self._ensure_collection(config.text_collection, config.text_embedding_size)
        self._ensure_collection(config.image_collection, config.image_embedding_size)

    def _ensure_collection(self, name: str, size: int) -> None:
        if self.client.collection_exists(name):
            return
        try:
            self.client.create_collection(
                collection_name=name,
                vectors_config=models.VectorParams(size=size, distance=models.Distance.COSINE),
            )
        except UnexpectedResponse:
            # Une autre requête a pu la créer entre-temps : seul un échec réel est remonté.
            if not self.client.collection_exists(name):
                raise

    @staticmethod
    def _point_id(element_id: str, document_id: str) -> str:
        return str(uuid.uuid5(uuid.NAMESPACE_URL, f"maintidoc:{document_id}:{element_id}"))

    def replace_document(
        self,
        info: DocumentInfo,
        text_elements: list[DocumentElement],
        text_vectors: list[list[float]],
        image_elements: list[DocumentElement],
        image_vectors: list[list[float]],
        image_keys: dict[str, str],
    ) -> None:
        self.delete_document(info.document_id)
        self._upsert(self.config.text_collection, info, text_elements, text_vectors, {})
        self._upsert(self.config.image_collection, info, image_elements, image_vectors, image_keys)

    def delete_document(self, document_id: str) -> None:
        selector = models.FilterSelector(
            filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="document_id", match=models.MatchValue(value=document_id)
                    )
                ]
            )
        )
        for collection in (self.config.text_collection, self.config.image_collection):
            self.client.delete(collection_name=collection, points_selector=selector, wait=True)

    def delete_unrestricted(self) -> None:
        """Retire les éléments d'un ancien index, sans groupe d'accès."""
        selector = models.FilterSelector(
            filter=models.Filter(
                must=[models.IsEmptyCondition(is_empty=models.PayloadField(key="groups"))]
            )
        )
        for collection in (self.config.text_collection, self.config.image_collection):
            self.client.delete(collection_name=collection, points_selector=selector, wait=True)

    def _upsert(
        self,
        collection: str,
        info: DocumentInfo,
        elements: list[DocumentElement],
        vectors: list[list[float]],
        image_keys: dict[str, str],
    ) -> None:
        if len(elements) != len(vectors):
            raise ValueError("Le nombre d'éléments et de vecteurs doit être identique.")
        if not elements:
            return
        points = [
            models.PointStruct(
                id=self._point_id(element.element_id, info.document_id),
                vector=vector,
                payload={
                    "document_id": info.document_id,
                    "version": info.version,
                    "title": info.title,
                    "equipment_type": info.equipment_type,
                    "equipment_model": info.equipment_model,
                    "groups": info.groups,
                    "file_name": info.file_name,
                    "page": element.page,
                    "element_id": element.element_id,
                    "element_type": element.element_type.value,
                    "content": element.content,
                    "image_path": image_keys.get(element.element_id),
                },
            )
            for element, vector in zip(elements, vectors, strict=True)
        ]
        self.client.upsert(collection_name=collection, points=points, wait=True)

    def search_text(
        self,
        vector: list[float],
        limit: int,
        groups: list[str],
        pages: list[int] | None = None,
        equipment: list[str] | None = None,
    ) -> list[SearchHit]:
        return self._search(self.config.text_collection, vector, limit, groups, pages, equipment)

    def search_images(
        self,
        vector: list[float],
        limit: int,
        groups: list[str],
        pages: list[int] | None = None,
        equipment: list[str] | None = None,
    ) -> list[SearchHit]:
        return self._search(self.config.image_collection, vector, limit, groups, pages, equipment)

    def _search(
        self,
        collection: str,
        vector: list[float],
        limit: int,
        groups: list[str],
        pages: list[int] | None,
        equipment: list[str] | None,
    ) -> list[SearchHit]:
        # Le droit d'accès fait partie de la requête : un passage interdit n'est jamais récupéré.
        conditions = [models.FieldCondition(key="groups", match=models.MatchAny(any=groups))]
        if pages:
            conditions.append(models.FieldCondition(key="page", match=models.MatchAny(any=pages)))
        if equipment:
            same_model = [
                models.FieldCondition(key="equipment_model", match=models.MatchAny(any=equipment))
            ]
            if collection == self.config.text_collection:
                # Un texte général (budget, règle commune) peut aussi parler de cet équipement.
                same_model.append(
                    models.IsEmptyCondition(is_empty=models.PayloadField(key="equipment_model"))
                )
            conditions.append(models.Filter(should=same_model))
        points = self.client.query_points(
            collection_name=collection,
            query=vector,
            query_filter=models.Filter(must=conditions),
            limit=limit,
            with_payload=True,
        ).points
        return [
            SearchHit.model_validate({**(point.payload or {}), "score": float(point.score)})
            for point in points
        ]

    def find_image(self, document_id: str, element_id: str) -> SearchHit | None:
        points = self.client.retrieve(
            self.config.image_collection,
            ids=[self._point_id(element_id, document_id)],
            with_payload=True,
        )
        return SearchHit.model_validate({**points[0].payload, "score": 0.0}) if points else None

    def counts(self) -> dict[str, int]:
        return {
            "text_and_tables": self.client.count(self.config.text_collection, exact=True).count,
            "images": self.client.count(self.config.image_collection, exact=True).count,
        }
