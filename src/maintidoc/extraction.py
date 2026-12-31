from __future__ import annotations

import hashlib
import re
from collections.abc import Callable
from pathlib import Path

import pdfplumber
import pymupdf
from llama_index.core.node_parser import SentenceSplitter
from llama_index.readers.file import PyMuPDFReader

from maintidoc.config import Settings
from maintidoc.embeddings import OllamaVisionCaptioner
from maintidoc.models import DocumentElement, DocumentInfo, ElementType

ProgressCallback = Callable[[str, float], None]


def document_id_for(path: Path) -> str:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    stem = re.sub(r"[^a-zA-Z0-9_-]+", "-", path.stem).strip("-").lower()
    return f"{stem}-{digest}"


def table_to_markdown(table: list[list[object | None]]) -> str:
    rows = [[str(cell or "").replace("\n", " ").strip() for cell in row] for row in table]
    if len(rows) < 2 or not any(any(cell for cell in row) for row in rows):
        return ""
    width = max(len(row) for row in rows)
    rows = [row + [""] * (width - len(row)) for row in rows]
    header = rows[0]
    body = rows[1:]
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(["---"] * width) + " |"]
    lines.extend("| " + " | ".join(row) + " |" for row in body)
    return "\n".join(lines)


MIN_FIGURE_AREA_RATIO = 0.05
MIN_FIGURE_PATH_ITEMS = 60


def vector_figure_areas(page: pymupdf.Page) -> list[pymupdf.Rect]:
    """Zones dessinées en vectoriel (cartes, schémas), absentes des images incorporées."""
    drawings = page.get_drawings()
    if not drawings:
        return []
    rasters = [pymupdf.Rect(info["bbox"]) for info in page.get_image_info()]
    areas = []
    for cluster in page.cluster_drawings(drawings=drawings):
        area = pymupdf.Rect(cluster) & page.rect
        if area.is_empty or area.get_area() < MIN_FIGURE_AREA_RATIO * page.rect.get_area():
            continue
        # Les aplats et cadres décoratifs comptent peu de tracés, une carte des centaines.
        items = sum(len(d["items"]) for d in drawings if area.contains(d["rect"]))
        covered = max(((area & raster).get_area() for raster in rasters), default=0.0)
        if items >= MIN_FIGURE_PATH_ITEMS and covered < 0.8 * area.get_area():
            areas.append(area)
    return areas


class MultimodalPDFExtractor:
    """Extraction séparée du texte, des tableaux et des images d'un PDF."""

    def __init__(self, config: Settings) -> None:
        self.config = config
        self.splitter = SentenceSplitter(
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
        )
        self.captioner = OllamaVisionCaptioner(config) if config.enable_vlm_captions else None

    def extract(
        self,
        pdf_path: Path,
        info: DocumentInfo,
        progress: ProgressCallback | None = None,
    ) -> tuple[list[DocumentElement], int]:
        path = pdf_path.resolve()
        if not path.exists() or path.suffix.lower() != ".pdf":
            raise FileNotFoundError(f"PDF introuvable : {path}")

        doc_id = info.document_id
        output_dir = self.config.extracted_dir / doc_id
        output_dir.mkdir(parents=True, exist_ok=True)

        if progress:
            progress("Extraction du texte avec LlamaIndex", 0.05)
        text_elements, page_texts = self._extract_text(path, doc_id)
        text_elements += self._extract_scanned_pages(path, doc_id, page_texts)

        if progress:
            progress("Extraction des tableaux", 0.35)
        table_elements = self._extract_tables(path, doc_id)

        if progress:
            progress("Extraction des images", 0.60)
        image_elements, page_count = self._extract_images(
            path, doc_id, output_dir, page_texts, progress
        )

        figure_elements = self._extract_vector_figures(path, doc_id, output_dir, page_texts)

        elements = text_elements + table_elements + image_elements + figure_elements
        for element in elements:
            # Un passage isolé doit rester identifiable : « voyant orange » dépend de l'équipement.
            element.file_name = info.file_name
            element.content = (
                f"{info.title} (version {info.version}), page {element.page}\n{element.content}"
            )
        return elements, page_count

    def _extract_text(
        self, path: Path, doc_id: str
    ) -> tuple[list[DocumentElement], dict[int, str]]:
        documents = PyMuPDFReader().load(file_path=path)
        elements: list[DocumentElement] = []
        page_texts: dict[int, str] = {}
        for page_index, document in enumerate(documents, start=1):
            page = int(document.metadata.get("page_label") or page_index)
            page_texts[page] = document.text
            nodes = self.splitter.get_nodes_from_documents([document])
            for chunk_index, node in enumerate(nodes, start=1):
                content = node.get_content().strip()
                if not content:
                    continue
                elements.append(
                    DocumentElement(
                        document_id=doc_id,
                        file_name=path.name,
                        page=page,
                        element_id=f"page_{page:03d}_text_{chunk_index:03d}",
                        element_type=ElementType.TEXT,
                        content=content,
                    )
                )
        return elements, page_texts

    def _extract_scanned_pages(
        self, path: Path, doc_id: str, page_texts: dict[int, str]
    ) -> list[DocumentElement]:
        """OCR Tesseract local des pages qui contiennent une image mais presque aucun texte."""
        elements: list[DocumentElement] = []
        with pymupdf.open(path) as pdf:
            for page_number, page in enumerate(pdf, start=1):
                if len(page.get_text().strip()) >= 20 or not page.get_images():
                    continue
                if not (self.config.tessdata_dir / "fra.traineddata").exists():
                    raise RuntimeError(
                        "Modèle OCR français absent : lancez « python scripts/setup_ocr.py »."
                    )
                textpage = page.get_textpage_ocr(
                    language="fra", dpi=200, full=True, tessdata=str(self.config.tessdata_dir)
                )
                content = page.get_text("text", textpage=textpage).strip()
                if len(content) < 20:
                    continue
                page_texts[page_number] = content
                elements.append(
                    DocumentElement(
                        document_id=doc_id,
                        file_name=path.name,
                        page=page_number,
                        element_id=f"page_{page_number:03d}_ocr_001",
                        element_type=ElementType.TEXT,
                        content=content,
                        metadata={"source": "ocr"},
                    )
                )
        return elements

    def _extract_tables(self, path: Path, doc_id: str) -> list[DocumentElement]:
        elements: list[DocumentElement] = []
        with pymupdf.open(path) as pymupdf_document, pdfplumber.open(path) as pdfplumber_document:
            for page_number, page in enumerate(pymupdf_document, start=1):
                detected_tables = [table.extract() for table in page.find_tables().tables]
                if not detected_tables:
                    detected_tables = (
                        pdfplumber_document.pages[page_number - 1].extract_tables() or []
                    )
                for table_index, table in enumerate(detected_tables, start=1):
                    markdown = table_to_markdown(table)
                    if len(markdown) < 20:
                        continue
                    elements.append(
                        DocumentElement(
                            document_id=doc_id,
                            file_name=path.name,
                            page=page_number,
                            element_id=f"page_{page_number:03d}_table_{table_index:03d}",
                            element_type=ElementType.TABLE,
                            content=markdown,
                        )
                    )
        return elements

    def _extract_vector_figures(
        self, path: Path, doc_id: str, output_dir: Path, page_texts: dict[int, str]
    ) -> list[DocumentElement]:
        elements: list[DocumentElement] = []
        with pymupdf.open(path) as pdf:
            for page_number, page in enumerate(pdf, start=1):
                for figure_index, area in enumerate(vector_figure_areas(page), start=1):
                    if len(elements) >= self.config.max_vector_figures_per_document:
                        return elements
                    clip = (area + (-12, -12, 12, 12)) & page.rect
                    element_id = f"page_{page_number:03d}_figure_{figure_index:03d}"
                    image_path = output_dir / f"{element_id}.png"
                    pixmap = page.get_pixmap(clip=clip, dpi=200)
                    pixmap.save(image_path)
                    labels = " ".join(page.get_text(clip=clip).split())
                    context = page_texts.get(page_number, "")
                    description = (
                        f"Figure vectorielle (carte, schéma ou infographie) de la page "
                        f"{page_number}. Textes lisibles dans la figure : {labels[:800] or 'aucun'}."
                        f" Contexte de la page : {context[:900]}"
                    )
                    if self.captioner:
                        try:
                            caption = self.captioner.describe(image_path, context)
                            description = (
                                f"{caption}\nTextes lisibles dans la figure : {labels[:800]}"
                            )
                        except Exception as exc:
                            description += f" [Description VLM indisponible : {exc}]"
                    elements.append(
                        DocumentElement(
                            document_id=doc_id,
                            file_name=path.name,
                            page=page_number,
                            element_id=element_id,
                            element_type=ElementType.IMAGE,
                            content=description,
                            image_path=image_path,
                            metadata={"width": pixmap.width, "height": pixmap.height},
                        )
                    )
        return elements

    def _extract_images(
        self,
        path: Path,
        doc_id: str,
        output_dir: Path,
        page_texts: dict[int, str],
        progress: ProgressCallback | None,
    ) -> tuple[list[DocumentElement], int]:
        pdf = pymupdf.open(path)
        elements: list[DocumentElement] = []
        seen_hashes: set[str] = set()
        image_count = 0
        for page_index, page in enumerate(pdf, start=1):
            for image_index, image in enumerate(page.get_images(full=True), start=1):
                if image_count >= self.config.max_images_per_document:
                    break
                extracted = pdf.extract_image(image[0])
                data = extracted["image"]
                width = int(extracted.get("width", 0))
                height = int(extracted.get("height", 0))
                digest = hashlib.sha256(data).hexdigest()
                if digest in seen_hashes or len(data) < 1500 or width < 120 or height < 120:
                    continue
                seen_hashes.add(digest)
                extension = extracted.get("ext", "png")
                image_path = (
                    output_dir / f"page_{page_index:03d}_image_{image_index:03d}.{extension}"
                )
                image_path.write_bytes(data)
                context = page_texts.get(page_index, "")
                description = f"Image extraite de la page {page_index}. Contexte : {context[:1000]}"
                if self.captioner:
                    try:
                        description = self.captioner.describe(image_path, context)
                    except Exception as exc:  # L'indexation CLIP reste possible si le VLM échoue.
                        description += f" [Description VLM indisponible : {exc}]"
                elements.append(
                    DocumentElement(
                        document_id=doc_id,
                        file_name=path.name,
                        page=page_index,
                        element_id=f"page_{page_index:03d}_image_{image_index:03d}",
                        element_type=ElementType.IMAGE,
                        content=description,
                        image_path=image_path,
                        metadata={"width": width, "height": height},
                    )
                )
                image_count += 1
                if progress:
                    progress(
                        f"Image {image_count} extraite",
                        min(
                            0.85,
                            0.60 + image_count / max(self.config.max_images_per_document, 1) * 0.25,
                        ),
                    )
        page_count = len(pdf)
        pdf.close()
        return elements, page_count
