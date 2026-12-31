from __future__ import annotations

import hashlib
import json
from pathlib import Path

from maintidoc.config import Settings
from maintidoc.embeddings import ClipEncoder, OllamaTextEmbedder
from maintidoc.extraction import MultimodalPDFExtractor, ProgressCallback, document_id_for
from maintidoc.models import DocumentInfo, ElementType, IndexingStats
from maintidoc.storage import MetadataStore, file_store
from maintidoc.vector_store import QdrantVectorStore

ALL_GROUPS = ["equipe-pompes", "equipe-convoyeurs", "responsables"]


def corpus_documents(config: Settings) -> list[tuple[Path, DocumentInfo]]:
    """Documents du manifeste synthétique, puis rapport UNICEF de démonstration."""
    documents: list[tuple[Path, DocumentInfo]] = []
    manifest_path = config.corpus_dir / "manifest.json"
    if manifest_path.exists():
        for entry in json.loads(manifest_path.read_text(encoding="utf-8"))["documents"]:
            documents.append(
                (config.corpus_dir / entry["file_name"], DocumentInfo.model_validate(entry))
            )
    if config.default_pdf.exists():
        documents.append((config.default_pdf, unicef_info(config)))
    return documents


def unicef_info(config: Settings) -> DocumentInfo:
    return DocumentInfo(
        document_id="rapport_unicef_bulgarie_2024",
        file_name=config.default_pdf.name,
        title="Rapport annuel UNICEF Bulgarie 2024",
        version="2024",
        equipment_type="hors-maintenance",
        groups=ALL_GROUPS,
    )


def uploaded_info(path: Path, title: str, equipment_type: str, groups: list[str]) -> DocumentInfo:
    return DocumentInfo(
        document_id=document_id_for(path),
        file_name=path.name,
        title=title or path.stem,
        equipment_type=equipment_type,
        groups=groups,
    )


class DocumentIndexer:
    def __init__(self, config: Settings) -> None:
        config.ensure_directories()
        self.config = config
        self.extractor = MultimodalPDFExtractor(config)
        self.text_embedder = OllamaTextEmbedder(config)
        self.clip = ClipEncoder(config)
        self.store = QdrantVectorStore(config)
        self.metadata = MetadataStore(config.database_url)
        self.files = file_store(config)

    def index(
        self, pdf_path: Path, info: DocumentInfo, progress: ProgressCallback | None = None
    ) -> IndexingStats:
        elements, page_count = self.extractor.extract(pdf_path, info, progress)
        texts = [element for element in elements if element.element_type != ElementType.IMAGE]
        images = [element for element in elements if element.element_type == ElementType.IMAGE]

        if progress:
            progress("Embeddings BGE-M3 du texte et des tableaux", 0.86)
        text_vectors = self.text_embedder.embed([element.content for element in texts])
        if progress:
            progress("Embeddings CLIP des images", 0.91)
        image_vectors = self.clip.embed_images([element.image_path for element in images])
        image_keys = {element.element_id: self.files.save(element.image_path) for element in images}

        if progress:
            progress("Écriture dans Qdrant", 0.97)
        stored = info.model_copy(
            update={
                "file_key": self.files.save(pdf_path),
                "sha256": hashlib.sha256(pdf_path.read_bytes()).hexdigest(),
                "pages": page_count,
            }
        )
        self.store.replace_document(stored, texts, text_vectors, images, image_vectors, image_keys)
        self.metadata.save_document(stored)
        if progress:
            progress("Indexation terminée", 1.0)
        return IndexingStats(
            document_id=info.document_id,
            pages=page_count,
            text_chunks=sum(element.element_type == ElementType.TEXT for element in texts),
            tables=sum(element.element_type == ElementType.TABLE for element in texts),
            images=len(images),
        )

    def index_corpus(self, progress: ProgressCallback | None = None) -> list[IndexingStats]:
        documents = corpus_documents(self.config)
        self.store.delete_unrestricted()
        stats = []
        for number, (path, info) in enumerate(documents):
            if progress:
                progress(f"{number + 1}/{len(documents)} : {info.title}", number / len(documents))
            stats.append(self.index(path, info))
        if progress:
            progress(f"{len(stats)} documents indexés", 1.0)
        return stats
