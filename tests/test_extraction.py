import pymupdf
import pytest

from maintidoc.config import Settings
from maintidoc.extraction import MultimodalPDFExtractor, table_to_markdown, vector_figure_areas
from maintidoc.models import DocumentInfo, ElementType


def test_table_to_markdown() -> None:
    table = [["Programme", "Dépenses"], ["Education", "100"], ["Health", None]]
    result = table_to_markdown(table)
    assert "| Programme | Dépenses |" in result
    assert "| Education | 100 |" in result
    assert "| Health |  |" in result


def test_empty_table() -> None:
    assert table_to_markdown([]) == ""
    assert table_to_markdown([[None, None]]) == ""
    assert table_to_markdown([["En-tête 1", "En-tête 2"]]) == ""


def test_vector_map_is_found_but_plain_frame_is_not() -> None:
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        shape = page.new_shape()
        for index in range(80):
            x = 100 + index * 3
            shape.draw_line((x, 100 + index % 7 * 20), (x + 3, 120 + index % 5 * 25))
        shape.finish(color=(0, 0, 0))
        shape.commit()
        page.draw_rect(pymupdf.Rect(100, 500, 400, 700), fill=(0.9, 0.9, 0.9))
        areas = vector_figure_areas(page)
    assert len(areas) == 1
    assert areas[0].y1 < 400


def test_unicef_map_on_page_16_is_extracted(tmp_path) -> None:
    config = Settings(enable_vlm_captions=False)
    if not config.default_pdf.exists():
        pytest.skip("PDF de démonstration absent")
    figures = MultimodalPDFExtractor(config)._extract_vector_figures(
        config.default_pdf, "doc", tmp_path, {}
    )
    maps = [figure for figure in figures if figure.page == 16]
    assert len(maps) == 1
    assert maps[0].element_type == ElementType.IMAGE
    assert maps[0].image_path.exists()


def test_scanned_page_is_read_by_ocr(tmp_path) -> None:
    config = Settings(extracted_dir=tmp_path)
    if not (config.tessdata_dir / "fra.traineddata").exists():
        pytest.skip("Modèle OCR français absent")
    path = config.corpus_dir / "inspection_pump_c.pdf"
    info = DocumentInfo(
        document_id="scan", file_name=path.name, title="Inspection PUMP-C", groups=["g"]
    )
    elements, pages = MultimodalPDFExtractor(config).extract(path, info)
    text = next(element for element in elements if element.element_type == ElementType.TEXT)
    assert pages == 1
    assert "210 mégohms" in text.content
    assert text.content.startswith("Inspection PUMP-C (version 1.0), page 1")
